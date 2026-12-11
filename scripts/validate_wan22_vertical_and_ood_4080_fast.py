#!/usr/bin/env python3
"""2-Swap Phase-Batched RTX 4080 Validation Suite (bit-exact match to standard runner, 5x faster!).

Instead of swapping 14B High/Low experts 10x per case (90 swaps = 75 min wasted PCIe traffic),
this runner:
  - Resumes cleanly from outputs/wan22_a14b_vertical_ood_validation.json (skips completed cases)
  - Phase A: Loads High-Noise 14B FP8 ONCE -> runs all High-Noise steps (t >= 900) for all
             pending cases & methods, checkpointing exact solver/scheduler state at the boundary!
  - Phase B: Swaps ONCE to Low-Noise 14B FP8 -> finishes all Low-Noise steps (t < 900)!
  - Phase C: Parks Low-Noise on CPU ONCE -> decodes all videos on GPU, computes full artifact
             metrics (min-PSNR, last-half PSNR, VGG-16, 2D-FFT H/V banding, sharpness retention,
             temporal flicker, NeDO internals), and saves public comparison grids!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine, load_wan22_a14b_fp8_expert
from nedo_diff.ode_solver import NeDOVideoODESolver, SolverHistory, make_flow_sigmas
from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2

# Reuse exact helper & metric definitions from the main validation script
from scripts.validate_wan22_vertical_and_ood_4080 import (
    DAVIS_DIR,
    OUT_DIR,
    OUT_JSON,
    V1_CKPT,
    V2_SHARP_CKPT,
    DynamicBlockOffloadManager,
    VGG16Perceptual,
    compute_pairwise_metrics,
    compute_video_intrinsic_artifacts,
    fit_image,
    make_synthetic_editorial_image,
    save_comparison_grid,
)


def make_unipc(num_steps: int, device: str = "cuda:0", flow_shift: float = 5.0):
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler
    sched = UniPCMultistepScheduler(
        num_train_timesteps=1000,
        use_flow_sigmas=True,
        flow_shift=flow_shift,
        prediction_type="flow_prediction",
        final_sigmas_type="zero",
        solver_order=2,
        solver_type="bh2",
        predict_x0=True,
        lower_order_final=True,
    )
    sched.set_timesteps(num_steps, device=device)
    return sched


def configure_expert_offload(expert: torch.nn.Module, n_offload: int, mgr: DynamicBlockOffloadManager, device: str = "cuda:0"):
    cur_off = len(mgr._offloaded_blocks)
    if cur_off == n_offload and next(expert.patch_embedding.parameters()).device.type == "cuda":
        return
    mgr.detach()
    total = len(expert.blocks)
    keep_gpu = max(0, total - n_offload)
    for name, child in expert.named_children():
        if name != "blocks":
            child.to(device)
    if hasattr(expert, "scale_shift_table"):
        expert._parameters["scale_shift_table"] = torch.nn.Parameter(
            expert.scale_shift_table.data.to(device), requires_grad=False
        )
    for idx in range(total):
        expert.blocks[idx].to(device if idx < keep_gpu else "cpu")
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    mgr.attach(expert, n_offload)


@torch.no_grad()
def run_cfg(expert, z_t, cond_dev, t_scalar: float, pe_dev, ne_dev, compute_dtype=torch.bfloat16):
    dev = z_t.device
    x_in = torch.cat([z_t, cond_dev], dim=1).to(device=dev, dtype=compute_dtype)
    t_in = torch.tensor([t_scalar], device=dev, dtype=torch.float32)
    t0 = time.perf_counter()
    vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe_dev, return_dict=False)[0].float()
    vu = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=ne_dev, return_dict=False)[0].float()
    torch.cuda.synchronize(dev)
    return vc, vu, time.perf_counter() - t0


@torch.no_grad()
def run_phase_for_method(
    phase: str,  # 'high' or 'low'
    expert,
    mname: str,
    state: dict,
    cond_dev: torch.Tensor,
    pe_dev: torch.Tensor,
    ne_dev: torch.Tensor,
    solver_v1: NeDOVideoODESolver,
    solver_v2: NeDODualExpertODESolverV2,
    guidance_scale: float = 3.5,
):
    dev = cond_dev.device
    boundary_ts = 900.0
    z_t = state["z_t"].to(dev)
    dit_sec = state.get("dit_sec", 0.0)

    if mname in ("teacher_40", "unipc_8"):
        sched = state["sched"]
        # Move any saved model_outputs inside UniPC to GPU
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to(dev)
        sched.sigmas = sched.sigmas.to(dev)
        sched.timesteps = sched.timesteps.to(dev)

        k = state["k"]
        num_steps = len(sched.timesteps)
        while k < num_steps:
            t_k = sched.timesteps[k]
            t_sc = float(t_k.item())
            is_low = t_sc < boundary_ts
            if phase == "high" and is_low:
                break
            if phase == "low" and not is_low:
                raise RuntimeError("Unexpected high step in low phase")
            vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
            dit_sec += dt
            v_cfg = vu + guidance_scale * (vc - vu)
            z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
            k += 1

        # Move UniPC buffers back to CPU so GPU stays clean
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
        state["k"] = k

    elif mname == "euler_8":
        sigmas = state["sigmas"].to(dev)
        timesteps = state["timesteps"].to(dev)
        k = state["k"]
        num_steps = len(timesteps)
        while k < num_steps:
            t_sc = float(timesteps[k].item())
            is_low = t_sc < boundary_ts
            if phase == "high" and is_low:
                break
            vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
            dit_sec += dt
            v_cfg = vu + guidance_scale * (vc - vu)
            z_t = z_t + (sigmas[k + 1] - sigmas[k]) * v_cfg
            k += 1
        state["k"] = k

    elif mname == "nedo_v1_8":
        sigmas = state["sigmas"].to(dev)
        timesteps = state["timesteps"].to(dev)
        hist: SolverHistory = state["hist_v1"]
        if hist.v_prev1 is not None:
            hist.v_prev1 = hist.v_prev1.to(dev)
        if hist.v_prev2 is not None:
            hist.v_prev2 = hist.v_prev2.to(dev)
        if hist.v_eff_prev is not None:
            hist.v_eff_prev = hist.v_eff_prev.to(dev)
        if hist.scale is not None:
            hist.scale = hist.scale.to(dev)
        k = state["k"]
        num_steps = len(timesteps)
        solver_v1.to(dev)
        while k < num_steps:
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            t_sc = float(timesteps[k].item())
            is_low = int(t_sc < boundary_ts)
            if phase == "high" and is_low:
                break
            vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
            dit_sec += dt
            eid_t = torch.tensor([float(is_low)], device=dev, dtype=torch.float32)
            p1_eid_t = None if hist.prev_expert_id is None else torch.tensor([float(hist.prev_expert_id)], device=dev, dtype=torch.float32)
            p2_eid_t = None if hist.prev2_expert_id is None else torch.tensor([float(hist.prev2_expert_id)], device=dev, dtype=torch.float32)
            z_next, v_eff, scale_new = solver_v1.step_velocity(
                z_t=z_t, v_cond=vc, v_uncond=vu,
                sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                guidance_scale=guidance_scale,
                v_prev1=hist.v_prev1, v_prev2=hist.v_prev2, v_eff_prev=hist.v_eff_prev,
                h_prev=torch.tensor([hist.h_prev], device=dev, dtype=torch.float32),
                scale_prev=hist.scale,
                expert_id=eid_t, prev_expert_id=p1_eid_t, prev2_expert_id=p2_eid_t,
            )
            v_cfg = vu + guidance_scale * (vc - vu)
            hist.v_prev2 = hist.v_prev1
            hist.v_prev1 = v_cfg
            hist.v_eff_prev = v_eff
            hist.h_prev = float((s_cur - s_nxt).item())
            hist.scale = scale_new
            hist.prev2_expert_id = hist.prev_expert_id
            hist.prev_expert_id = is_low
            hist.step_idx += 1
            z_t = z_next
            k += 1
        solver_v1.to("cpu")
        if hist.v_prev1 is not None:
            hist.v_prev1 = hist.v_prev1.cpu()
        if hist.v_prev2 is not None:
            hist.v_prev2 = hist.v_prev2.cpu()
        if hist.v_eff_prev is not None:
            hist.v_eff_prev = hist.v_eff_prev.cpu()
        if hist.scale is not None:
            hist.scale = hist.scale.cpu()
        state["k"] = k

    elif mname == "nedo_v2_8":
        solver_v2.to(dev)
        sigmas = solver_v2.sigma_sched.get_sigmas().to(dev, dtype=torch.float32)
        hist: SolverHistoryV2 = state["hist"]
        hist.v_hist = [x.to(dev) for x in hist.v_hist]
        hist.veff_hist = [x.to(dev) for x in hist.veff_hist]
        if hist.scale_global is not None:
            hist.scale_global = hist.scale_global.to(dev)
        step_logs = state["step_logs"]

        captured = {}
        def _mk(key):
            def _h(mod, inp, out):
                captured[key] = out.detach()
            return _h
        hooks = [
            solver_v2.solver_hi.dir_head.register_forward_hook(_mk("d_raw")),
            solver_v2.solver_hi.local_scale_head.register_forward_hook(_mk("ls_raw")),
            solver_v2.solver_lo.dir_head.register_forward_hook(_mk("d_raw")),
            solver_v2.solver_lo.local_scale_head.register_forward_hook(_mk("ls_raw")),
        ]
        k = state["k"]
        num_steps = len(sigmas) - 1
        try:
            while k < num_steps:
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                t_sc = float(s_cur.item() * 1000.0)
                is_low = t_sc < boundary_ts
                if phase == "high" and is_low:
                    break
                cur_eid = 1 if is_low else 0
                vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
                dit_sec += dt
                captured.clear()
                eid_t = torch.tensor([float(cur_eid)], device=dev, dtype=torch.float32)
                z_next, v_eff_actual, s_glob_new, v_cfg = solver_v2.step_velocity(
                    z_t=z_t, v_cond=vc, v_uncond=vu,
                    sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                    expert_id=eid_t, guidance_scale=guidance_scale,
                    v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                    h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                    scale_global_prev=hist.scale_global,
                )
                d_raw = captured.get("d_raw")
                ls_raw = captured.get("ls_raw")
                s_loc = torch.exp(0.35 * torch.tanh(ls_raw)) if ls_raw is not None else torch.ones(1)
                step_logs.append({
                    "k": k, "sigma": round(float(s_cur.item()), 4), "eid": cur_eid,
                    "s_global": round(float(s_glob_new.item()), 4),
                    "s_local_max": round(float(s_loc.max().item()), 4),
                    "d_raw_max": round(float(d_raw.abs().max().item()), 4) if d_raw is not None else 0.0,
                    "d_raw_rms": round(float(d_raw.pow(2).mean().sqrt().item()), 4) if d_raw is not None else 0.0,
                    "z_std": round(float(z_next.std().item()), 4),
                    "z_absmax": round(float(z_next.abs().max().item()), 4),
                })
                h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
                hist.push(v_cfg, v_eff_actual, h_k, cur_eid, s_glob_new, max_his=3)
                z_t = z_next
                k += 1
        finally:
            for h in hooks:
                h.remove()

        if phase == "low":
            state["z_full"] = solver_v2.refine_final(z_t).cpu()

        hist.v_hist = [x.cpu() for x in hist.v_hist]
        hist.veff_hist = [x.cpu() for x in hist.veff_hist]
        if hist.scale_global is not None:
            hist.scale_global = hist.scale_global.cpu()
        solver_v2.to("cpu")
        state["k"] = k

    state["z_t"] = z_t.cpu()
    state["dit_sec"] = dit_sec


def main():
    assert torch.cuda.is_available(), "No CUDA!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[4080-FastVal] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    all_cases = [
        dict(id="s1_labcoat_land_640x352_17f", suite="S1_landscape_in_domain", img_src="davis:lab-coat", fit="crop", width=640, height=352, frames=17, seed=42, offload=0,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion.",
             methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s1_labcoat_vert_352x640_17f", suite="S1_vertical_zero_shot", img_src="davis:lab-coat", fit="crop", width=352, height=640, frames=17, seed=42, offload=0,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion.",
             methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s1_parkour_land_640x352_17f", suite="S1_landscape_in_domain", img_src="davis:parkour", fit="crop", width=640, height=352, frames=17, seed=43, offload=3,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges.",
             methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s1_parkour_vert_352x640_17f", suite="S1_vertical_zero_shot", img_src="davis:parkour", fit="crop", width=352, height=640, frames=17, seed=43, offload=3,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges.",
             methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s1_dog_land_640x352_17f", suite="S1_landscape_in_domain", img_src="davis:dog", fit="crop", width=640, height=352, frames=17, seed=44, offload=3,
             prompt="A brown dog walks happily forward across an outdoor courtyard with crisp detailed fur texture and natural daylight.",
             methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s1_dog_vert_352x640_17f", suite="S1_vertical_zero_shot", img_src="davis:dog", fit="crop", width=352, height=640, frames=17, seed=44, offload=3,
             prompt="A brown dog walks happily forward across an outdoor courtyard with crisp detailed fur texture and natural daylight.",
             methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s2_labcoat_vert_480x832_65f_pad", suite="S2_studio_480x832_65f_pad", img_src="davis:lab-coat", fit="pad", width=480, height=832, frames=65, seed=42, offload=10,
             prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory.",
             methods=["teacher_40", "unipc_8", "nedo_v2_8"]),
        dict(id="s2_labcoat_vert_480x832_65f_crop", suite="S2_studio_480x832_65f_crop", img_src="davis:lab-coat", fit="crop", width=480, height=832, frames=65, seed=42, offload=10,
             prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory.",
             methods=["teacher_40", "unipc_8", "nedo_v2_8"]),
        dict(id="s3_dj_square_480x480_17f", suite="S3_ood_square_dark_indoor", img_src="davis:disc-jockey", fit="crop", width=480, height=480, frames=17, seed=45, offload=5,
             prompt="A disc jockey in a dimly lit club moves his hands over turntables under neon stage lights, sharp facial expression.",
             methods=["teacher_40", "unipc_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s3_synth_editorial_land_640x352_17f", suite="S3_ood_non_davis_domain_land", img_src="synth:editorial", fit="crop", width=640, height=352, frames=17, seed=46, offload=3,
             prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes.",
             methods=["teacher_40", "unipc_8", "nedo_v1_8", "nedo_v2_8"]),
        dict(id="s3_synth_editorial_vert_352x640_17f", suite="S3_ood_non_davis_domain_vert", img_src="synth:editorial", fit="crop", width=352, height=640, frames=17, seed=46, offload=3,
             prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes.",
             methods=["teacher_40", "unipc_8", "nedo_v1_8", "nedo_v2_8"]),
    ]

    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text())
    else:
        results = {"gpu": gpu_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}

    pending = [c for c in all_cases if c["id"] not in results["cases"]]
    print(f"[4080-FastVal] Already done: {len(results['cases'])}, Pending: {len(pending)} -> {[c['id'] for c in pending]}", flush=True)
    if not pending:
        print("[4080-FastVal] Nothing pending!", flush=True)
        return

    t_all = time.perf_counter()
    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([c["prompt"] for c in pending] + [DEFAULT_NEG_PROMPT]))
    prompt_embs = eng.encode_prompts(all_prompts)  # Instant SHA-256 cache HIT!
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache = {}
    for c in pending:
        raw_img = Image.open(DAVIS_DIR / c["img_src"].split(":", 1)[1] / "00000.jpg") if c["img_src"].startswith("davis:") else make_synthetic_editorial_image(800, 800)
        img_fit = fit_image(raw_img, c["width"], c["height"], c["fit"])
        cond_cache[c["id"]] = eng.prepare_i2v_condition(img_fit, c["height"], c["width"], c["frames"]).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    ck_v1 = torch.load(V1_CKPT, map_location="cpu", weights_only=False)
    solver_v1 = NeDOVideoODESolver(**ck_v1["model_kwargs"]).eval()
    solver_v1.load_state_dict(ck_v1.get("state_dict") or ck_v1["model"])

    ck_v2 = torch.load(V2_SHARP_CKPT, map_location="cpu", weights_only=False)
    solver_v2 = NeDODualExpertODESolverV2(**ck_v2["model_kwargs"]).eval()
    solver_v2.load_state_dict(ck_v2["state_dict"], strict=True)

    # Initialize per-(case, method) states on CPU
    states: dict[str, dict[str, dict]] = {}
    for c in pending:
        cid = c["id"]
        T_lat = (c["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        z0 = torch.randn((1, 16, T_lat, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        states[cid] = {}
        for mname in c["methods"]:
            st = {"z_t": z0.clone(), "k": 0, "dit_sec": 0.0}
            if mname == "teacher_40":
                st["sched"] = make_unipc(40, device="cpu", flow_shift=5.0)
            elif mname == "unipc_8":
                st["sched"] = make_unipc(8, device="cpu", flow_shift=5.0)
            elif mname == "euler_8":
                sched_e = make_unipc(8, device="cpu", flow_shift=5.0)
                st["sigmas"] = sched_e.sigmas.float().cpu()
                st["timesteps"] = sched_e.timesteps.cpu()
            elif mname == "nedo_v1_8":
                sig, ts = make_flow_sigmas(8, flow_shift=5.0)
                st["sigmas"], st["timesteps"] = sig.cpu(), ts.cpu()
                st["hist_v1"] = SolverHistory()
            elif mname == "nedo_v2_8":
                st["hist"] = SolverHistoryV2()
                st["step_logs"] = []
            states[cid][mname] = st

    mgr = DynamicBlockOffloadManager("cuda:0")

    # ---- PHASE A: HIGH-NOISE EXPERT ONCE FOR ALL PENDING CASES ----
    print("\n================ PHASE A: HIGH-NOISE 14B FP8 (SINGLE LOAD!) ================", flush=True)
    t_a = time.perf_counter()
    high_expert = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for ci, c in enumerate(pending):
        cid = c["id"]
        configure_expert_offload(high_expert, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [Hi {ci+1}/{len(pending)}] {cid} (offload={c['offload']})...", flush=True)
        for mname in c["methods"]:
            run_phase_for_method("high", high_expert, mname, states[cid][mname], cond_dev, pe_dev, ne_dev, solver_v1, solver_v2)
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()
    mgr.detach()
    del high_expert
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase A complete in {time.perf_counter()-t_a:.1f}s!]", flush=True)

    # ---- PHASE B: LOW-NOISE EXPERT ONCE FOR ALL PENDING CASES ----
    print("\n================ PHASE B: LOW-NOISE 14B FP8 (SINGLE LOAD!) ================", flush=True)
    t_b = time.perf_counter()
    low_expert = load_wan22_a14b_fp8_expert(eng.low_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for ci, c in enumerate(pending):
        cid = c["id"]
        configure_expert_offload(low_expert, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [Lo {ci+1}/{len(pending)}] {cid} (offload={c['offload']})...", flush=True)
        for mname in c["methods"]:
            t_m = time.perf_counter()
            run_phase_for_method("low", low_expert, mname, states[cid][mname], cond_dev, pe_dev, ne_dev, solver_v1, solver_v2)
            print(f"     {mname:12s} done ({time.perf_counter()-t_m:.1f}s Lo, total_dit={states[cid][mname]['dit_sec']:.1f}s)", flush=True)
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()
    mgr.detach()
    del low_expert
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase B complete in {time.perf_counter()-t_b:.1f}s!]", flush=True)

    # ---- PHASE C: VAE DECODE + FULL ARTIFACT METRICS + COMPARISON GRIDS ----
    print("\n================ PHASE C: DECODE + ARTIFACT METRICS + STRIPS ================", flush=True)
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")

    for c in pending:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        latents = {}
        timings = {}
        v2_tel = None
        for mname in c["methods"]:
            st = states[cid][mname]
            if mname == "nedo_v2_8":
                latents["nedo_v2_dagger_8"] = st["z_t"]
                latents["nedo_v2_full_8"] = st["z_full"]
                timings["nedo_v2_dagger_8"] = round(st["dit_sec"], 2)
                timings["nedo_v2_full_8"] = round(st["dit_sec"], 2)
                logs = st["step_logs"]
                v2_tel = {
                    "dit_sec": round(st["dit_sec"], 2),
                    "s_global_min": min(s["s_global"] for s in logs),
                    "s_local_max": max(s["s_local_max"] for s in logs),
                    "d_raw_max": max(s["d_raw_max"] for s in logs),
                    "d_raw_rms_max": max(s["d_raw_rms"] for s in logs),
                    "z_absmax": max(s["z_absmax"] for s in logs),
                    "steps": logs,
                }
            else:
                latents[mname] = st["z_t"]
                timings[mname] = round(st["dit_sec"], 2)

        decoded = {m: eng.decode_video(lat) for m, lat in latents.items()}
        ref_vid = decoded["teacher_40"]
        ref_lat = latents["teacher_40"]
        t_intr = compute_video_intrinsic_artifacts(ref_vid)

        case_metrics = {
            "suite": c["suite"],
            "width": W, "height": H, "frames": F_num, "fit": c["fit"], "img_src": c["img_src"],
            "teacher_40_intrinsic": t_intr,
            "teacher_40_dit_sec": timings["teacher_40"],
            "v2_telemetry": v2_tel,
            "methods": {},
        }
        print(f"\n--- {cid} ({W}x{H} {F_num}f fit={c['fit']}) ---", flush=True)
        print(f"  [Teacher 40st] hband={t_intr['hband_mean']:.2f} vband={t_intr['vband_mean']:.2f} sharpRet={t_intr['sharp_retention']:.3f} fdiff={t_intr['fdiff_mean']:.2f}", flush=True)
        for mname in latents:
            if mname == "teacher_40":
                continue
            pm = compute_pairwise_metrics(decoded[mname], ref_vid, latents[mname], ref_lat, vgg)
            pm["dit_sec"] = timings[mname]
            case_metrics["methods"][mname] = pm
            print(
                f"  [{mname:16s}] latRMSE={pm['lat_rmse']:.4f} | PSNR={pm['psnr_mean']:.2f} (lastH={pm['psnr_last_half']:.2f}, min={pm['psnr_min']:.2f}) | "
                f"SSIM={pm['ssim_mean']:.4f} (min={pm['ssim_min']:.4f}) | VGG={pm['vgg_dist']:.4f} | "
                f"hband={pm['hband_mean']:.2f} ({pm['hband_ratio_vs_teacher']:.2f}x) | sharpRet={pm['sharp_retention']:.3f} | fErr={pm['temp_flicker_err']:.2f}",
                flush=True,
            )
        if v2_tel:
            print(f"  [v2 Telemetry]     s_glob_min={v2_tel['s_global_min']:.3f} | s_loc_max={v2_tel['s_local_max']:.3f} | d_raw_max={v2_tel['d_raw_max']:.3f} | z_absmax={v2_tel['z_absmax']:.2f}", flush=True)

        grid_rows = [("UniPC 40st\n(Teacher)", decoded["teacher_40"])]
        label_map = {
            "unipc_8": "UniPC 8st",
            "euler_8": "Euler 8st",
            "nedo_v1_8": "NeDO v1 8st\n(16-clip)",
            "nedo_v2_dagger_8": "NeDO v2 DAgger\n8st (48-clip)",
            "nedo_v2_full_8": "NeDO v2 FULL\n8st (+Refiner)",
        }
        for k_m in ["unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_dagger_8", "nedo_v2_full_8"]:
            if k_m in decoded:
                m_d = case_metrics["methods"][k_m]
                lbl = f"{label_map[k_m]}\nRMSE {m_d['lat_rmse']:.3f} | minP {m_d['psnr_min']:.1f}\nVGG {m_d['vgg_dist']:.3f} | HB {m_d['hband_mean']:.1f}"
                grid_rows.append((lbl, decoded[k_m]))
        grid_path = OUT_DIR / f"val4080_{cid}.png"
        save_comparison_grid(grid_path, f"{cid} ({W}x{H}, {F_num}f, fit={c['fit']}) — RTX 4080 Validation", grid_rows)
        case_metrics["strip_png"] = str(grid_path)

        results["cases"][cid] = case_metrics
        OUT_JSON.write_text(json.dumps(results, indent=2))
        del decoded, latents
        torch.cuda.empty_cache()

    results["fast_resume_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[4080-FastVal] ALL 11 CASES COMPLETE! Fast batch took {results['fast_resume_elapsed_sec']/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
