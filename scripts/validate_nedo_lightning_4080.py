#!/usr/bin/env python3
"""Phase C: Controlled Artifact-Sensitive A/B Validation of Dedicated 1-NFE NeDO-Lightning Solvers on RTX 4080.

Evaluates all trained 1-NFE NeDO-Lightning checkpoints:
  - nedo_lightning_3st_inspan.pt      (3 NFEs, 46K params, 100% grid/length-invariant)
  - nedo_lightning_3st_full_offline.pt (3 NFEs, 7.52M params)
  - nedo_lightning_3st_full_dagger.pt  (3 NFEs, 7.52M params + gentle live DAgger)
  - nedo_lightning_4st_inspan.pt      (4 NFEs, 46K params, 100% grid/length-invariant)
  - nedo_lightning_4st_full_offline.pt (4 NFEs, 7.52M params)
  - nedo_lightning_4st_full_dagger.pt  (4 NFEs, 7.52M params + gentle live DAgger)

Head-to-head against:
  - LTX Euler 3st & 4st (3 / 4 NFEs)
  - LTX UniPC 3st & 4st (3 / 4 NFEs)
  - LTX UniPC 12st Teacher (12 NFEs — ground-truth Lightning target!)

Across 6 unseen multi-bucket artifact-sensitive scenes:
  1. s1_labcoat_land_640x352_17f      (slow 16:9)
  2. s1_labcoat_vert_352x640_17f      (vertical 9:16)
  3. s1_parkour_vert_352x640_17f      (fast motion 9:16)
  4. s2_labcoat_vert_480x832_65f_crop (long 65f 9:16 — 2x temporal extrapolation!)
  5. s3_dj_square_480x480_17f         (1:1 dark indoor OOD)
  6. s3_synth_editorial_land_640x352_17f (non-DAVIS graphic OOD)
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
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.build_granularity_curvature_frontier import radial_psd_and_ehf
from scripts.validate_wan22_vertical_and_ood_4080 import (
    DAVIS_DIR,
    OUT_DIR,
    DynamicBlockOffloadManager,
    VGG16Perceptual,
    compute_pairwise_metrics,
    compute_video_intrinsic_artifacts,
    fit_image,
    make_synthetic_editorial_image,
    save_comparison_grid,
)
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc

CKPT_DIR = Path("/mnt/disk2/deflow/checkpoints")
OUT_JSON = OUT_DIR / "wan22_a14b_nedo_lightning_validation.json"


@torch.no_grad()
def run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev):
    dev = z_t.device
    x_in = torch.cat([z_t, cond_dev], dim=1).to(dtype=torch.bfloat16)
    t_in = torch.tensor([t_sc], device=dev, dtype=torch.float32)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe_dev, return_dict=False)[0].float()
    torch.cuda.synchronize(dev)
    return vc, time.perf_counter() - t0


@torch.no_grad()
def step_classical_phase(phase: str, expert, st: dict, cond_dev, pe_dev):
    dev = cond_dev.device
    z_t = st["z_t"].to(dev)
    sigmas = st["sigmas"].to(dev)
    sched = st.get("sched")
    if sched is not None:
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to(dev)
        sched.sigmas = sched.sigmas.to(dev)
        sched.timesteps = sched.timesteps.to(dev)

    k = st["k"]
    N = len(sigmas) - 1
    while k < N:
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        is_low = t_sc < 900.0
        if phase == "high" and is_low:
            break
        vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
        st["dit_sec"] += dt
        if st["kind"] == "euler":
            z_t = z_t + (s_nxt - s_cur) * vc
        else:
            z_t = sched.step(vc, sched.timesteps[k], z_t, return_dict=False)[0].float()
        k += 1

    if sched is not None:
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
    st["z_t"] = z_t.cpu()
    st["k"] = k


@torch.no_grad()
def step_nedo_phase(phase: str, expert, solver: NeDODualExpertODESolverV2, st: dict, cond_dev, pe_dev):
    dev = cond_dev.device
    z_t = st["z_t"].to(dev)
    solver.to(dev)
    sigmas = solver.sigma_sched.get_sigmas().to(dev, dtype=torch.float32)
    hist: SolverHistoryV2 = st["hist"]
    hist.v_hist = [x.to(dev) for x in hist.v_hist]
    hist.veff_hist = [x.to(dev) for x in hist.veff_hist]
    if hist.scale_global is not None:
        hist.scale_global = hist.scale_global.to(dev)

    k = st["k"]
    N = len(sigmas) - 1
    while k < N:
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        is_low = (k >= solver.sigma_sched.n_hi) or (t_sc < 900.0)
        if phase == "high" and is_low:
            break
        cur_eid = 1 if is_low else 0
        vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
        st["dit_sec"] += dt
        eid_t = torch.tensor([float(cur_eid)], device=dev, dtype=torch.float32)
        z_next, v_act, sg_new, v_cfg = solver.step_velocity(
            z_t=z_t, v_cond=vc, v_uncond=vc, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
            expert_id=eid_t, guidance_scale=1.0,
            v_hist=hist.v_hist, veff_hist=hist.veff_hist,
            h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
        )
        st["s_glob_min"] = min(st["s_glob_min"], float(sg_new.item()))
        hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), cur_eid, sg_new, max_his=3)
        z_t = z_next
        k += 1

    hist.v_hist = [x.cpu() for x in hist.v_hist]
    hist.veff_hist = [x.cpu() for x in hist.veff_hist]
    if hist.scale_global is not None:
        hist.scale_global = hist.scale_global.cpu()
    solver.to("cpu")
    st["z_t"] = z_t.cpu()
    st["k"] = k


def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[PhaseC-Val-NeDO-LTX] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    cases = [
        dict(id="s1_labcoat_land_640x352_17f", img_src="davis:lab-coat", width=640, height=352, frames=17, seed=42, offload=5,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_labcoat_vert_352x640_17f", img_src="davis:lab-coat", width=352, height=640, frames=17, seed=42, offload=5,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_vert_352x640_17f", img_src="davis:parkour", width=352, height=640, frames=17, seed=43, offload=5,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
        dict(id="s2_labcoat_vert_480x832_65f_crop", img_src="davis:lab-coat", width=480, height=832, frames=65, seed=42, offload=12,
             prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory."),
        dict(id="s3_dj_square_480x480_17f", img_src="davis:disc-jockey", width=480, height=480, frames=17, seed=45, offload=6,
             prompt="A disc jockey in a dimly lit club moves his hands over turntables under neon stage lights, sharp facial expression."),
        dict(id="s3_synth_editorial_land_640x352_17f", img_src="synth:editorial", width=640, height=352, frames=17, seed=46, offload=5,
             prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes."),
    ]

    def _load(name):
        p = CKPT_DIR / name
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = NeDODualExpertODESolverV2(**ck["model_kwargs"]).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        return m

    nedo_solvers = {
        "nedo_ltx_3st_inspan": _load("nedo_lightning_3st_inspan.pt"),
        "nedo_ltx_3st_1hi2lo_inspan": _load("nedo_lightning_3st_1hi2lo_inspan.pt"),
        "nedo_ltx_3st_off": _load("nedo_lightning_3st_full_offline.pt"),
        "nedo_ltx_3st_dag": _load("nedo_lightning_3st_full_dagger.pt"),
        "nedo_ltx_4st_inspan": _load("nedo_lightning_4st_inspan.pt"),
        "nedo_ltx_4st_off": _load("nedo_lightning_4st_full_offline.pt"),
        "nedo_ltx_4st_dag": _load("nedo_lightning_4st_full_dagger.pt"),
    }

    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    prompt_embs = eng.encode_prompts(list(dict.fromkeys([c["prompt"] for c in cases])))
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache = {}
    for c in cases:
        raw = Image.open(DAVIS_DIR / c["img_src"].split(":", 1)[1] / "00000.jpg").convert("RGB") if c["img_src"].startswith("davis:") else make_synthetic_editorial_image(800, 800)
        cond_cache[c["id"]] = eng.prepare_i2v_condition(fit_image(raw, c["width"], c["height"], "crop"), c["height"], c["width"], c["frames"]).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    states = {}
    for c in cases:
        cid = c["id"]
        T_lat = (c["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        z0 = torch.randn((1, 16, T_lat, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        st = {}
        for n in [3, 4]:
            su = make_unipc(n, "cpu", 5.0)
            st[f"ltx_euler_{n}st"] = {"mode": "cl", "kind": "euler", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": su.sigmas.float().clone()}
            st[f"ltx_unipc_{n}st"] = {"mode": "cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": su.sigmas.float().clone(), "sched": su}
        su12 = make_unipc(12, "cpu", 5.0)
        st["ltx_unipc_12st"] = {"mode": "cl", "kind": "unipc", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sigmas": su12.sigmas.float().clone(), "sched": su12}
        for sname in nedo_solvers:
            st[sname] = {"mode": "nedo", "z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "hist": SolverHistoryV2(), "s_glob_min": 10.0}
        states[cid] = st

    mgr = DynamicBlockOffloadManager("cuda:0")
    lora_files = {
        "high": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"),
        "low": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"),
    }
    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        print(f"\n================ PHASE C ({phase.upper()}) ================", flush=True)
        expert = load_wan22_a14b_fp8_expert(path, device="cuda:0", compute_dtype=eng.compute_dtype)
        attach_lora_to_fp8_expert(expert, lora_files[phase], strength=1.0)
        torch.cuda.empty_cache()
        for ci, c in enumerate(cases):
            cid = c["id"]
            configure_expert_offload(expert, c["offload"], mgr, "cuda:0")
            cond_dev = cond_cache[cid].to("cuda:0")
            pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
            print(f"  [{phase} {ci+1}/{len(cases)}] {cid}...", flush=True)
            for mname, mst in states[cid].items():
                if mst["mode"] == "cl":
                    step_classical_phase(phase, expert, mst, cond_dev, pe_dev)
                else:
                    step_nedo_phase(phase, expert, nedo_solvers[mname], mst, cond_dev, pe_dev)
            del cond_dev, pe_dev
            torch.cuda.empty_cache()
        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    results = {"gpu": gpu_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}

    for c in cases:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        print(f"\n[EVAL] {cid} ({W}x{H}, {F_num}f)", flush=True)
        decoded = {mname: eng.decode_video(mst["z_t"].to("cuda:0")) for mname, mst in states[cid].items()}
        ref_lat = states[cid]["ltx_unipc_12st"]["z_t"]
        ref_vid = decoded["ltx_unipc_12st"]
        ref_intr = compute_video_intrinsic_artifacts(ref_vid)
        ref_psd = radial_psd_and_ehf(ref_vid)

        case_res = {"width": W, "height": H, "frames": F_num, "ref_12st": {**ref_intr, "e_hf": ref_psd["e_hf"], "dit_sec": round(states[cid]["ltx_unipc_12st"]["dit_sec"], 2)}, "methods": {}}
        for mname, mst in states[cid].items():
            if mname == "ltx_unipc_12st":
                continue
            pw = compute_pairwise_metrics(decoded[mname], ref_vid, mst["z_t"], ref_lat, vgg)
            psd = radial_psd_and_ehf(decoded[mname])
            pw["e_hf"] = psd["e_hf"]
            pw["dit_sec"] = round(mst["dit_sec"], 2)
            if mst["mode"] == "nedo":
                pw["s_glob_min"] = round(mst["s_glob_min"], 4)
            case_res["methods"][mname] = pw
            print(
                f"  {mname:22s} | dit={pw['dit_sec']:5.1f}s | RMSE={pw['lat_rmse']:.3f} PSNR={pw['psnr_mean']:5.2f} minP={pw['psnr_min']:5.2f} "
                f"VGG={pw['vgg_dist']:.3f} | shRet={pw['sharp_retention']:.2f} E_HF={pw['e_hf']:.4f} HB={pw['hband_mean']:.2f} flk={pw['temp_flicker_err']:.2f}",
                flush=True,
            )

        rows = [("LTX UniPC 12st Ref", ref_vid)]
        for k_row, lbl in [
            ("ltx_euler_3st", "LTX Euler 3st"),
            ("ltx_unipc_3st", "LTX UniPC 3st"),
            ("nedo_ltx_3st_1hi2lo_inspan", "NeDO-LTX 3st 1+2 InSpan"),
            ("nedo_ltx_3st_off", "NeDO-LTX 3st Full"),
            ("ltx_euler_4st", "LTX Euler 4st"),
            ("ltx_unipc_4st", "LTX UniPC 4st"),
            ("nedo_ltx_4st_inspan", "NeDO-LTX 4st InSpan"),
            ("nedo_ltx_4st_off", "NeDO-LTX 4st Full"),
            ("nedo_ltx_4st_dag", "NeDO-LTX 4st DAgger"),
        ]:
            m = case_res["methods"][k_row]
            rows.append((f"{lbl}\nP={m['psnr_mean']:.1f} V={m['vgg_dist']:.2f}", decoded[k_row]))
        sp = OUT_DIR / f"val4080_nedo_ltx_{cid}.png"
        save_comparison_grid(sp, f"Phase C NeDO-Lightning A/B: {cid} ({W}x{H}, {F_num}f)", rows)
        case_res["strip_png"] = sp.name
        results["cases"][cid] = case_res

    results["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Phase C Validation complete in {results['elapsed_min']} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
