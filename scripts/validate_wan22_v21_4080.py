#!/usr/bin/env python3
"""Step 7: 2-Swap Phase-Batched Before/After Artifact-Sensitive Validation of NeDO-Solver v2.1 on RTX 4080.

Evaluates `v2.1-InSpan (46K)` and `v2.1-Full-DAgger (7.5M)` (plus `v2.1-Full-Offline`) against
`Official UniPC 40st Teacher` on the EXACT same 11 controlled cases (same seeds/prompts/crops)
as the baseline validation (`outputs/wan22_a14b_vertical_ood_validation.json`), logging all
artifact-sensitive metrics (Min-PSNR, Last-Half PSNR, VGG-16, 2D-FFT Banding, Sharpness Retention,
Temporal Flicker, and s_global/s_local/d_raw stability telemetry).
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

from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine, load_wan22_a14b_fp8_expert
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
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc, run_cfg

CKPT_INSPAN = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_inspan.pt"
CKPT_FULL_OFF = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_offline.pt"
CKPT_FULL_DAG = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_dagger.pt"
OUT_JSON = Path("/mnt/disk2/deflow/outputs/wan22_a14b_v21_validation.json")


@torch.no_grad()
def run_v21_phase(phase: str, expert, solver: NeDODualExpertODESolverV2, state: dict, cond_dev, pe_dev, ne_dev):
    dev = cond_dev.device
    boundary_ts = 900.0
    gs = 3.5
    z_t = state["z_t"].to(dev)
    dit_sec = state["dit_sec"]
    solver.to(dev)
    sigmas = solver.sigma_sched.get_sigmas().to(dev, dtype=torch.float32)
    hist: SolverHistoryV2 = state["hist"]
    hist.v_hist = [x.to(dev) for x in hist.v_hist]
    hist.veff_hist = [x.to(dev) for x in hist.veff_hist]
    if hist.scale_global is not None:
        hist.scale_global = hist.scale_global.to(dev)
    step_logs = state["step_logs"]

    captured = {}
    hooks = []
    if not solver.inspan_only:
        def _mk(key):
            def _h(mod, inp, out):
                captured[key] = out.detach()
            return _h
        hooks = [
            solver.solver_hi.dir_head.register_forward_hook(_mk("d_raw")),
            solver.solver_hi.local_scale_head.register_forward_hook(_mk("ls_raw")),
            solver.solver_lo.dir_head.register_forward_hook(_mk("d_raw")),
            solver.solver_lo.local_scale_head.register_forward_hook(_mk("ls_raw")),
        ]

    k = state["k"]
    N = len(sigmas) - 1
    try:
        while k < N:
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
            z_next, v_eff_actual, s_glob_new, v_cfg = solver.step_velocity(
                z_t=z_t, v_cond=vc, v_uncond=vu,
                sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                expert_id=eid_t, guidance_scale=gs,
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
                "z_absmax": round(float(z_next.abs().max().item()), 4),
            })
            h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
            hist.push(v_cfg, v_eff_actual, h_k, cur_eid, s_glob_new, max_his=3)
            z_t = z_next
            k += 1
    finally:
        for h in hooks:
            h.remove()

    hist.v_hist = [x.cpu() for x in hist.v_hist]
    hist.veff_hist = [x.cpu() for x in hist.veff_hist]
    if hist.scale_global is not None:
        hist.scale_global = hist.scale_global.cpu()
    solver.to("cpu")
    state["z_t"] = z_t.cpu()
    state["dit_sec"] = dit_sec
    state["k"] = k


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


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[v2.1-Validation] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    cases = [
        dict(id="s1_labcoat_land_640x352_17f", suite="S1_landscape_in_domain", img_src="davis:lab-coat", fit="crop", width=640, height=352, frames=17, seed=42, offload=3,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_labcoat_vert_352x640_17f", suite="S1_vertical_zero_shot", img_src="davis:lab-coat", fit="crop", width=352, height=640, frames=17, seed=42, offload=3,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_land_640x352_17f", suite="S1_landscape_in_domain", img_src="davis:parkour", fit="crop", width=640, height=352, frames=17, seed=43, offload=3,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
        dict(id="s1_parkour_vert_352x640_17f", suite="S1_vertical_zero_shot", img_src="davis:parkour", fit="crop", width=352, height=640, frames=17, seed=43, offload=3,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
        dict(id="s1_dog_land_640x352_17f", suite="S1_landscape_in_domain", img_src="davis:dog", fit="crop", width=640, height=352, frames=17, seed=44, offload=3,
             prompt="A brown dog walks happily forward across an outdoor courtyard with crisp detailed fur texture and natural daylight."),
        dict(id="s1_dog_vert_352x640_17f", suite="S1_vertical_zero_shot", img_src="davis:dog", fit="crop", width=352, height=640, frames=17, seed=44, offload=3,
             prompt="A brown dog walks happily forward across an outdoor courtyard with crisp detailed fur texture and natural daylight."),
        dict(id="s2_labcoat_vert_480x832_65f_crop", suite="S2_studio_480x832_65f_crop", img_src="davis:lab-coat", fit="crop", width=480, height=832, frames=65, seed=42, offload=10,
             prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory."),
        dict(id="s3_dj_square_480x480_17f", suite="S3_ood_square_dark_indoor", img_src="davis:disc-jockey", fit="crop", width=480, height=480, frames=17, seed=45, offload=5,
             prompt="A disc jockey in a dimly lit club moves his hands over turntables under neon stage lights, sharp facial expression."),
        dict(id="s3_synth_editorial_land_640x352_17f", suite="S3_ood_non_davis_domain_land", img_src="synth:editorial", fit="crop", width=640, height=352, frames=17, seed=46, offload=3,
             prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes."),
        dict(id="s3_synth_editorial_vert_352x640_17f", suite="S3_ood_non_davis_domain_vert", img_src="synth:editorial", fit="crop", width=352, height=640, frames=17, seed=46, offload=3,
             prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes."),
    ]

    t_all = time.perf_counter()
    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([c["prompt"] for c in cases] + [DEFAULT_NEG_PROMPT]))
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache = {}
    for c in cases:
        raw = Image.open(DAVIS_DIR / c["img_src"].split(":", 1)[1] / "00000.jpg") if c["img_src"].startswith("davis:") else make_synthetic_editorial_image(800, 800)
        cond_cache[c["id"]] = eng.prepare_i2v_condition(fit_image(raw, c["width"], c["height"], c["fit"]), c["height"], c["width"], c["frames"]).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    def _load(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = NeDODualExpertODESolverV2(**ck["model_kwargs"]).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        return m

    solvers = {
        "v21_inspan_8": _load(CKPT_INSPAN),
        "v21_full_off_8": _load(CKPT_FULL_OFF),
        "v21_full_dag_8": _load(CKPT_FULL_DAG),
    }

    states = {}
    for c in cases:
        cid = c["id"]
        T_lat = (c["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        z0 = torch.randn((1, 16, T_lat, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        states[cid] = {"teacher_40": {"z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "sched": make_unipc(40, "cpu", 5.0)}}
        for sname in solvers:
            states[cid][sname] = {"z_t": z0.clone(), "k": 0, "dit_sec": 0.0, "hist": SolverHistoryV2(), "step_logs": []}

    mgr = DynamicBlockOffloadManager("cuda:0")
    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        print(f"\n================ v2.1 VAL PHASE {phase.upper()} ================", flush=True)
        expert = load_wan22_a14b_fp8_expert(path, device="cuda:0", compute_dtype=eng.compute_dtype)
        for ci, c in enumerate(cases):
            cid = c["id"]
            configure_expert_offload(expert, c["offload"], mgr, "cuda:0")
            cond_dev = cond_cache[cid].to("cuda:0")
            pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
            ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
            print(f"  [{phase} {ci+1}/{len(cases)}] {cid}...", flush=True)
            run_teacher_phase(phase, expert, states[cid]["teacher_40"], cond_dev, pe_dev, ne_dev)
            for sname, smod in solvers.items():
                run_v21_phase(phase, expert, smod, states[cid][sname], cond_dev, pe_dev, ne_dev)
            del cond_dev, pe_dev, ne_dev
            torch.cuda.empty_cache()
        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    # Decode & evaluate
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    results = {"gpu": gpu_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}

    for c in cases:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        ref_lat = states[cid]["teacher_40"]["z_t"]
        ref_vid = eng.decode_video(ref_lat)
        t_intr = compute_video_intrinsic_artifacts(ref_vid)
        cm = {"suite": c["suite"], "width": W, "height": H, "frames": F_num, "fit": c["fit"], "teacher_40_intrinsic": t_intr, "methods": {}, "telemetry": {}}
        grid_rows = [("UniPC 40st\n(Teacher)", ref_vid)]
        print(f"\n--- {cid} ({W}x{H} {F_num}f) ---", flush=True)
        for sname in solvers:
            lat = states[cid][sname]["z_t"]
            vid = eng.decode_video(lat)
            pm = compute_pairwise_metrics(vid, ref_vid, lat, ref_lat, vgg)
            pm["dit_sec"] = round(states[cid][sname]["dit_sec"], 2)
            logs = states[cid][sname]["step_logs"]
            tel = {
                "s_global_min": min(s["s_global"] for s in logs),
                "s_global_max": max(s["s_global"] for s in logs),
                "s_local_max": max(s["s_local_max"] for s in logs),
                "d_raw_max": max(s["d_raw_max"] for s in logs),
            }
            cm["methods"][sname] = pm
            cm["telemetry"][sname] = tel
            print(
                f"  [{sname:15s}] RMSE={pm['lat_rmse']:.4f} | PSNR={pm['psnr_mean']:.2f} (lastH={pm['psnr_last_half']:.2f}, min={pm['psnr_min']:.2f}) | "
                f"VGG={pm['vgg_dist']:.4f} | HB={pm['hband_mean']:.2f}({pm['hband_ratio_vs_teacher']:.2f}x) | shRet={pm['sharp_retention']:.3f} | "
                f"fErr={pm['temp_flicker_err']:.2f} | sG=[{tel['s_global_min']:.2f},{tel['s_global_max']:.2f}] dMax={tel['d_raw_max']:.2f}",
                flush=True,
            )
            grid_rows.append((f"{sname}\nRMSE {pm['lat_rmse']:.3f} | minP {pm['psnr_min']:.1f}\nVGG {pm['vgg_dist']:.3f} | HB {pm['hband_mean']:.1f}", vid))

        gp = OUT_DIR / f"val4080_v21_{cid}.png"
        save_comparison_grid(gp, f"v2.1 Validation — {cid} ({W}x{H}, {F_num}f)", grid_rows)
        cm["strip_png"] = str(gp)
        results["cases"][cid] = cm
        OUT_JSON.write_text(json.dumps(results, indent=2))

    results["elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[v2.1-Validation] ALL {len(cases)} CASES COMPLETE in {results['elapsed_sec']/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
