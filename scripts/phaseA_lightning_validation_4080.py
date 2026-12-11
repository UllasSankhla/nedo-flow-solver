#!/usr/bin/env python3
"""Phase A: Diagnostic Step-Sweep & Zero-Shot Audit of LightX2V 4-Step Lightning LoRA on RTX 4080.

Uses 2-Swap Phase-Batching (loads High-Noise FP8 once, Low-Noise FP8 once -> zero RAM swap thrashing!)
with lossless BF16 runtime LoRA adapters (`attach_lora_to_fp8_expert`).

Tests 4 representative scenes from our artifact-sensitive suite:
  1. s1_labcoat_land_640x352_17f   (slow 16:9)          + 40st Undistilled Teacher
  2. s1_labcoat_vert_352x640_17f   (vertical 9:16)      + 40st Undistilled Teacher
  3. s1_parkour_vert_352x640_17f   (fast motion 9:16)   + 40st Undistilled Teacher
  4. s2_labcoat_vert_480x832_65f_crop (long 65f 9:16)   (vs 8st Lightning + intrinsic metrics)

Methods swept (all Lightning runs at CFG=1.0, 1 NFE/step):
  - Euler: 2st, 3st (shift=5), 3st_1hi2lo ([1.0, 0.8333, 0.625, 0.0]), 4st, 6st, 8st
  - UniPC: 2st, 3st (shift=5), 3st_1hi2lo ([1.0, 0.8333, 0.625, 0.0]), 4st, 6st, 8st
  - Zero-shot existing NeDO v2.1 on Lightning: v21_inspan_4st, v21_full_4st, v21_inspan_3st_1hi2lo
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_LIGHTNING_LORA_DIR,
    DEFAULT_NEG_PROMPT,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.validate_wan22_vertical_and_ood_4080 import (
    DAVIS_DIR,
    OUT_DIR,
    DynamicBlockOffloadManager,
    VGG16Perceptual,
    compute_pairwise_metrics,
    compute_video_intrinsic_artifacts,
    fit_image,
    save_comparison_grid,
)
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc, run_cfg

CKPT_INSPAN = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_inspan.pt"
CKPT_FULL_OFF = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_offline.pt"
TEACHER_CACHE_DIR = Path("/mnt/disk2/deflow/data/wan22_phaseA_teacher_cache")
OUT_JSON = Path("/mnt/disk2/deflow/outputs/wan22_a14b_phaseA_lightning_audit.json")


@torch.no_grad()
def run_1nfe(expert, z_t: torch.Tensor, cond_dev: torch.Tensor, t_scalar: float, pe_dev: torch.Tensor):
    dev = z_t.device
    x_in = torch.cat([z_t, cond_dev], dim=1).to(dtype=torch.bfloat16)
    t_in = torch.tensor([t_scalar], device=dev, dtype=torch.float32)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe_dev, return_dict=False)[0].float()
    torch.cuda.synchronize(dev)
    return vc, time.perf_counter() - t0


def make_custom_unipc(sigmas_list: list[float], device: str = "cpu"):
    sched = make_unipc(len(sigmas_list) - 1, device=device, flow_shift=5.0)
    sig = torch.tensor(sigmas_list, dtype=torch.float32, device=device)
    ts = (sig[:-1] * 1000.0).to(dtype=torch.float32, device=device)
    sched.sigmas = sig
    sched.timesteps = ts
    sched._step_index = None
    sched._begin_index = None
    return sched


@torch.no_grad()
def run_teacher_phase(phase: str, expert, state: dict, cond_dev, pe_dev, ne_dev):
    dev = cond_dev.device
    boundary_ts = 900.0
    gs = 3.5
    z_t = state["z_t"].to(dev)
    dit_sec = state["dit_sec"]
    sched = state["sched"]
    if hasattr(sched, "model_outputs"):
        sched.model_outputs = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
    if hasattr(sched, "timestep_list"):
        sched.timestep_list = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
    if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
        sched.last_sample = sched.last_sample.to(dev)
    sched.sigmas = sched.sigmas.to(dev)
    sched.timesteps = sched.timesteps.to(dev)

    k = state["k"]
    while k < len(sched.timesteps):
        t_k = sched.timesteps[k]
        t_sc = float(t_k.item())
        is_low = t_sc < boundary_ts
        if phase == "high" and is_low:
            break
        vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
        dit_sec += dt
        v_cfg = vu + gs * (vc - vu)
        z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
        k += 1

    if hasattr(sched, "model_outputs"):
        sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
    if hasattr(sched, "timestep_list"):
        sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
    if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
        sched.last_sample = sched.last_sample.cpu()
    state["z_t"] = z_t.cpu()
    state["dit_sec"] = dit_sec
    state["k"] = k


@torch.no_grad()
def run_ltx_classical_phase(phase: str, expert, state: dict, cond_dev, pe_dev):
    dev = cond_dev.device
    boundary_ts = 900.0
    z_t = state["z_t"].to(dev)
    dit_sec = state["dit_sec"]
    kind = state["kind"]
    sigmas = state["sigmas"].to(dev)
    sched = state.get("sched")
    if sched is not None:
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to(dev)
        sched.sigmas = sched.sigmas.to(dev)
        sched.timesteps = sched.timesteps.to(dev)

    k = state["k"]
    N = len(sigmas) - 1
    while k < N:
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        is_low = t_sc < boundary_ts
        if phase == "high" and is_low:
            break
        vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
        dit_sec += dt
        if kind == "euler":
            z_t = z_t + (s_nxt - s_cur) * vc
        else:
            t_k = sched.timesteps[k]
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        k += 1

    if sched is not None:
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
    state["z_t"] = z_t.cpu()
    state["dit_sec"] = dit_sec
    state["k"] = k


@torch.no_grad()
def run_ltx_v21_phase(phase: str, expert, solver: NeDODualExpertODESolverV2, state: dict, cond_dev, pe_dev):
    dev = cond_dev.device
    boundary_ts = 900.0
    z_t = state["z_t"].to(dev)
    dit_sec = state["dit_sec"]
    sigmas = state["sigmas"].to(dev)
    solver.to(dev)
    hist: SolverHistoryV2 = state["hist"]
    hist.v_hist = [x.to(dev) for x in hist.v_hist]
    hist.veff_hist = [x.to(dev) for x in hist.veff_hist]
    if hist.scale_global is not None:
        hist.scale_global = hist.scale_global.to(dev)

    k = state["k"]
    N = len(sigmas) - 1
    while k < N:
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        is_low = t_sc < boundary_ts
        if phase == "high" and is_low:
            break
        cur_eid = 1 if is_low else 0
        vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
        dit_sec += dt
        eid_t = torch.tensor([float(cur_eid)], device=dev, dtype=torch.float32)
        z_next, v_eff_actual, s_glob_new, v_cfg = solver.step_velocity(
            z_t=z_t, v_cond=vc, v_uncond=vc,
            sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
            expert_id=eid_t, guidance_scale=1.0,
            v_hist=hist.v_hist, veff_hist=hist.veff_hist,
            h_hist=hist.h_hist, eid_hist=hist.eid_hist,
            scale_global_prev=hist.scale_global,
        )
        h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
        hist.push(v_cfg, v_eff_actual, h_k, cur_eid, s_glob_new, max_his=3)
        z_t = z_next
        k += 1

    hist.v_hist = [x.cpu() for x in hist.v_hist]
    hist.veff_hist = [x.cpu() for x in hist.veff_hist]
    if hist.scale_global is not None:
        hist.scale_global = hist.scale_global.cpu()
    solver.to("cpu")
    state["z_t"] = z_t.cpu()
    state["dit_sec"] = dit_sec
    state["k"] = k


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[PhaseA-Lightning] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"
    TEACHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cases = [
        dict(id="s1_labcoat_land_640x352_17f", suite="S1_slow_16x9", img_src="davis:lab-coat", fit="crop", width=640, height=352, frames=17, seed=42, offload=5, has_teacher40=True,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_labcoat_vert_352x640_17f", suite="S1_vertical_9x16", img_src="davis:lab-coat", fit="crop", width=352, height=640, frames=17, seed=42, offload=5, has_teacher40=True,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_vert_352x640_17f", suite="S1_fast_motion_9x16", img_src="davis:parkour", fit="crop", width=352, height=640, frames=17, seed=43, offload=5, has_teacher40=True,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
        dict(id="s2_labcoat_vert_480x832_65f_crop", suite="S2_long_65f_9x16", img_src="davis:lab-coat", fit="crop", width=480, height=832, frames=65, seed=42, offload=12, has_teacher40=False,
             prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory."),
    ]

    t_all = time.perf_counter()
    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([c["prompt"] for c in cases] + [DEFAULT_NEG_PROMPT]))
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache = {}
    for c in cases:
        raw = Image.open(DAVIS_DIR / c["img_src"].split(":", 1)[1] / "00000.jpg")
        cond_cache[c["id"]] = eng.prepare_i2v_condition(fit_image(raw, c["width"], c["height"], c["fit"]), c["height"], c["width"], c["frames"]).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    def _load_v21(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = NeDODualExpertODESolverV2(**ck["model_kwargs"]).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        return m

    solvers_v21 = {
        "inspan": _load_v21(CKPT_INSPAN),
        "full": _load_v21(CKPT_FULL_OFF),
    }

    # Build method states per case
    ANCHOR_3ST_1HI2LO = [1.0, 0.8333333, 0.625, 0.0]
    ANCHOR_4ST = [1.0, 0.9375, 0.8333333, 0.625, 0.0]

    states = {}
    for c in cases:
        cid = c["id"]
        T_lat = (c["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        z0 = torch.randn((1, 16, T_lat, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        st = {}
        t_cache_file = TEACHER_CACHE_DIR / f"{cid}_teacher40.pt"
        if c["has_teacher40"]:
            if t_cache_file.exists():
                cached = torch.load(t_cache_file, map_location="cpu", weights_only=False)
                st["teacher_40"] = {"z_t": cached["z_t"], "k": 40, "dit_sec": cached["dit_sec"], "cached": True}
            else:
                st["teacher_40"] = {"z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sched": make_unipc(40, "cpu", 5.0), "cached": False}

        # Classical Lightning sweeps
        if c["frames"] <= 17:
            step_list = [2, 3, 4, 6, 8]
            for n in step_list:
                s_u = make_unipc(n, "cpu", 5.0)
                st[f"ltx_euler_{n}st"] = {"mode": "ltx_cl", "kind": "euler", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": s_u.sigmas.float().clone()}
                st[f"ltx_unipc_{n}st"] = {"mode": "ltx_cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": s_u.sigmas.float().clone(), "sched": s_u}
            # Smart 3st anchor subset (1 Hi + 2 Lo on exact Seko-V1 training anchors)
            st["ltx_euler_3st_1hi2lo"] = {"mode": "ltx_cl", "kind": "euler", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_3ST_1HI2LO, dtype=torch.float32)}
            st["ltx_unipc_3st_1hi2lo"] = {"mode": "ltx_cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_3ST_1HI2LO, dtype=torch.float32), "sched": make_custom_unipc(ANCHOR_3ST_1HI2LO, "cpu")}
            # Zero-shot existing v2.1 on Lightning
            st["ltx_v21_inspan_4st"] = {"mode": "ltx_v21", "v21_key": "inspan", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_4ST, dtype=torch.float32), "hist": SolverHistoryV2()}
            st["ltx_v21_full_4st"] = {"mode": "ltx_v21", "v21_key": "full", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_4ST, dtype=torch.float32), "hist": SolverHistoryV2()}
            st["ltx_v21_inspan_3st_1hi2lo"] = {"mode": "ltx_v21", "v21_key": "inspan", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_3ST_1HI2LO, dtype=torch.float32), "hist": SolverHistoryV2()}
        else:
            # 65f long-clip focused sweep (25 NFEs total ~6 min!)
            for n in [3, 4, 6, 8]:
                s_u = make_unipc(n, "cpu", 5.0)
                st[f"ltx_euler_{n}st"] = {"mode": "ltx_cl", "kind": "euler", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": s_u.sigmas.float().clone()}
            st["ltx_unipc_4st"] = {"mode": "ltx_cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_4ST, dtype=torch.float32), "sched": make_unipc(4, "cpu", 5.0)}
            st["ltx_unipc_3st_1hi2lo"] = {"mode": "ltx_cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_3ST_1HI2LO, dtype=torch.float32), "sched": make_custom_unipc(ANCHOR_3ST_1HI2LO, "cpu")}
            st["ltx_unipc_8st"] = {"mode": "ltx_cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": make_unipc(8, "cpu", 5.0).sigmas.float().clone(), "sched": make_unipc(8, "cpu", 5.0)}
            st["ltx_v21_inspan_4st"] = {"mode": "ltx_v21", "v21_key": "inspan", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": torch.tensor(ANCHOR_4ST, dtype=torch.float32), "hist": SolverHistoryV2()}
        states[cid] = st

    mgr = DynamicBlockOffloadManager("cuda:0")
    lora_files = {
        "high": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"),
        "low": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"),
    }

    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        print(f"\n================ PHASE A ({phase.upper()} EXPERT) ================", flush=True)
        expert = load_wan22_a14b_fp8_expert(path, device="cuda:0", compute_dtype=eng.compute_dtype)

        # 1) Undistilled 40-step Teacher pass BEFORE attaching Lightning LoRA
        for c in cases:
            cid = c["id"]
            if c["has_teacher40"] and not states[cid]["teacher_40"]["cached"]:
                configure_expert_offload(expert, max(3, c["offload"] - 2), mgr, "cuda:0")
                cond_dev = cond_cache[cid].to("cuda:0")
                pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
                ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
                print(f"  [{phase} Teacher-40st] {cid}...", flush=True)
                run_teacher_phase(phase, expert, states[cid]["teacher_40"], cond_dev, pe_dev, ne_dev)
                del cond_dev, pe_dev, ne_dev
                torch.cuda.empty_cache()

        # 2) Attach lossless BF16 Lightning LoRA in-place (<0.8s)
        mgr.detach()
        attach_lora_to_fp8_expert(expert, lora_files[phase], strength=1.0)
        torch.cuda.empty_cache()

        # 3) Run all Lightning methods for this phase
        for ci, c in enumerate(cases):
            cid = c["id"]
            configure_expert_offload(expert, c["offload"], mgr, "cuda:0")
            cond_dev = cond_cache[cid].to("cuda:0")
            pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
            print(f"  [{phase} Lightning {ci+1}/{len(cases)}] {cid}...", flush=True)
            for mname, mst in states[cid].items():
                if mname == "teacher_40":
                    continue
                if mst["mode"] == "ltx_cl":
                    run_ltx_classical_phase(phase, expert, mst, cond_dev, pe_dev)
                elif mst["mode"] == "ltx_v21":
                    run_ltx_v21_phase(phase, expert, solvers_v21[mst["v21_key"]], mst, cond_dev, pe_dev)
            del cond_dev, pe_dev
            torch.cuda.empty_cache()

        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    # Save cached Teacher 40st latents for future Phase B/C reuse
    for c in cases:
        cid = c["id"]
        if c["has_teacher40"] and not states[cid]["teacher_40"]["cached"]:
            t_cache_file = TEACHER_CACHE_DIR / f"{cid}_teacher40.pt"
            torch.save({"z_t": states[cid]["teacher_40"]["z_t"], "dit_sec": states[cid]["teacher_40"]["dit_sec"]}, t_cache_file)
            print(f"  [CACHED] {t_cache_file}", flush=True)

    # Decode & compute artifact-sensitive metrics
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    results = {"gpu": gpu_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}

    for c in cases:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        print(f"\n[EVAL] Decoding & scoring {cid} ({W}x{H}, {F_num}f)...", flush=True)
        decoded = {}
        intrinsics = {}
        for mname, mst in states[cid].items():
            vid = eng.decode_video(mst["z_t"].to("cuda:0"))
            decoded[mname] = vid
            intrinsics[mname] = compute_video_intrinsic_artifacts(vid)
            intrinsics[mname]["dit_sec"] = round(float(mst["dit_sec"]), 2)

        ref_t40_lat = states[cid]["teacher_40"]["z_t"] if c["has_teacher40"] else None
        ref_t40_vid = decoded["teacher_40"] if c["has_teacher40"] else None
        ref_l8_lat = states[cid]["ltx_unipc_8st"]["z_t"]
        ref_l8_vid = decoded["ltx_unipc_8st"]

        case_res = {
            "suite": c["suite"], "width": W, "height": H, "frames": F_num, "fit": c["fit"],
            "has_teacher40": c["has_teacher40"],
            "teacher_40_intrinsic": intrinsics.get("teacher_40"),
            "methods": {},
        }
        for mname, mst in states[cid].items():
            if mname == "teacher_40":
                continue
            entry = {"dit_sec": round(float(mst["dit_sec"]), 2), "intrinsic": intrinsics[mname]}
            if ref_t40_vid is not None:
                entry["vs_teacher40"] = compute_pairwise_metrics(decoded[mname], ref_t40_vid, mst["z_t"], ref_t40_lat, vgg)
            entry["vs_ltx_unipc_8st"] = compute_pairwise_metrics(decoded[mname], ref_l8_vid, mst["z_t"], ref_l8_lat, vgg)
            case_res["methods"][mname] = entry

            if ref_t40_vid is not None:
                mt = entry["vs_teacher40"]
                ml = entry["vs_ltx_unipc_8st"]
                print(
                    f"  {mname:26s} | dit={entry['dit_sec']:5.1f}s | vsT40: RMSE={mt['lat_rmse']:.3f} PSNR={mt['psnr_mean']:5.2f} minP={mt['psnr_min']:5.2f} VGG={mt['vgg_dist']:.3f} | "
                    f"vsL8: RMSE={ml['lat_rmse']:.3f} PSNR={ml['psnr_mean']:5.2f} VGG={ml['vgg_dist']:.3f} | shRet={intrinsics[mname]['sharp_retention']:.2f} fdiff={intrinsics[mname]['fdiff_mean']:.2f}",
                    flush=True,
                )
            else:
                ml = entry["vs_ltx_unipc_8st"]
                print(
                    f"  {mname:26s} | dit={entry['dit_sec']:5.1f}s | vsL8: RMSE={ml['lat_rmse']:.3f} PSNR={ml['psnr_mean']:5.2f} minP={ml['psnr_min']:5.2f} VGG={ml['vgg_dist']:.3f} | "
                    f"shRet={intrinsics[mname]['sharp_retention']:.2f} HB={intrinsics[mname]['hband_mean']:.2f} fdiff={intrinsics[mname]['fdiff_mean']:.2f} flkErr={ml['temp_flicker_err']:.2f}",
                    flush=True,
                )

        # Save visual contact sheet (curated rows so it is crystal clear to inspect)
        strip_rows = []
        if ref_t40_vid is not None:
            strip_rows.append(("Teacher 40st (80 NFE)", ref_t40_vid))
            for k_row, lbl in [
                ("ltx_euler_2st", "LTX Euler 2st"),
                ("ltx_euler_3st", "LTX Euler 3st"),
                ("ltx_unipc_3st_1hi2lo", "LTX UniPC 3st 1+2"),
                ("ltx_euler_4st", "LTX Euler 4st"),
                ("ltx_unipc_4st", "LTX UniPC 4st"),
                ("ltx_unipc_8st", "LTX UniPC 8st"),
                ("ltx_v21_inspan_4st", "ZS v2.1-InSpan 4st"),
                ("ltx_v21_full_4st", "ZS v2.1-Full 4st"),
            ]:
                if k_row in decoded:
                    mt = case_res["methods"][k_row]["vs_teacher40"]
                    strip_rows.append((f"{lbl}\nP={mt['psnr_mean']:.1f} V={mt['vgg_dist']:.2f}", decoded[k_row]))
        else:
            for k_row, lbl in [
                ("ltx_euler_3st", "LTX Euler 3st"),
                ("ltx_unipc_3st_1hi2lo", "LTX UniPC 3st 1+2"),
                ("ltx_euler_4st", "LTX Euler 4st"),
                ("ltx_unipc_4st", "LTX UniPC 4st"),
                ("ltx_euler_6st", "LTX Euler 6st"),
                ("ltx_unipc_8st", "LTX UniPC 8st"),
                ("ltx_v21_inspan_4st", "ZS v2.1-InSpan 4st"),
            ]:
                if k_row in decoded:
                    intr = intrinsics[k_row]
                    strip_rows.append((f"{lbl}\n{intr['dit_sec']:.0f}s sh={intr['sharp_retention']:.2f}", decoded[k_row]))

        strip_path = OUT_DIR / f"val4080_phaseA_{cid}.png"
        save_comparison_grid(strip_path, f"Phase A Lightning LoRA Audit: {cid} ({W}x{H}, {F_num}f)", strip_rows)
        case_res["strip_png"] = strip_path.name
        results["cases"][cid] = case_res

    results["total_elapsed_min"] = round((time.perf_counter() - t_all) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Phase A Lightning Audit finished in {results['total_elapsed_min']:.2f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
