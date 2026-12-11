#!/usr/bin/env python3
"""Calibrated Hybrid Handoff Sweep on RTX 4080 (~6-7 min):
Diagnoses & tests fixes for the Hybrid High->Low excess-movement / misalignment seam!

Compares (all Low-Noise Lightning steps strictly at CFG=1.0, 1 NFE/step):
  1. full_ltx_4st            (Matched Full Lightning LoRA High+Low, CFG=1.0, 4 NFEs)
  2. hyb_cfg35_str10_s900    (Uncalibrated Hybrid: NeDO v2.1 High CFG=3.5 -> Low LoRA s=1.0 @ 0.900)
  3. hyb_cfg18_str10_s900    (Calibrated A: Lower High CFG=1.8 -> Low LoRA s=1.0 @ 0.900)
  4. hyb_cfg20_str07_s900    (Calibrated B: High CFG=2.0 -> Softer Low LoRA s=0.7 @ 0.900)
  5. hyb_cfg25_str06_s900    (Calibrated C: High CFG=2.5 -> Softer Low LoRA s=0.6 @ 0.900)
  6. hyb_cfg20_str10_s833    (Calibrated D: Undist High CFG=2.0 -> 0.8333 -> Low LoRA s=1.0 @ exact Seko [0.8333, 0.625, 0.0]!)
  7. hyb_cfg10_str10_s900    (Calibrated E: Pure CFG=1.0 Undist High -> Low LoRA s=1.0 @ 0.900 — zero CFG mismatch, ONLY 5 NFEs!)

Evaluates on:
  - s1_labcoat_vert_352x640_17f (vertical 9:16 + cached Teacher 40st)
  - s1_parkour_vert_352x640_17f (fast motion 9:16 + cached Teacher 40st)
  - s2_labcoat_vert_480x832_65f_crop (long 4s 65f vertical!)
Measuring: fdiff (excess movement), Flow-Corr vs T40, Flow-Jerk, Warp-Err, shRet, E_HF, PSNR, VGG + visual contact sheets!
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
    FP8ScaledLinear,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.analyze_hybrid_physics_4080 import compute_physics_metrics
from scripts.build_granularity_curvature_frontier import radial_psd_and_ehf
from scripts.phaseA_lightning_validation_4080 import make_custom_unipc, run_1nfe
from scripts.test_hybrid_nedo_hi_ltx_lo_4080 import CKPT_V21_FULL, TEACHER_CACHE_DIR, run_ltx_low_unipc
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

OUT_JSON = OUT_DIR / "wan22_a14b_hybrid_calibrated_handoff.json"


def set_lora_strength(expert, strength: float, alpha: float = 8.0, rank: float = 64.0) -> None:
    sc = float(strength) * (alpha / rank)
    for m in expert.modules():
        if isinstance(m, FP8ScaledLinear) and m.lora_down is not None:
            m.lora_scale = sc


@torch.no_grad()
def run_v21_high_custom_gs(expert, v21_solver: NeDODualExpertODESolverV2, z0: torch.Tensor, cond_dev, pe_dev, ne_dev, gs: float, target_end_sigma: float = 0.900):
    dev = cond_dev.device
    v21_solver.to(dev)
    base_sigs = v21_solver.sigma_sched.get_sigmas().detach().to(dev, dtype=torch.float32)
    n_hi = v21_solver.sigma_sched.n_hi
    if abs(target_end_sigma - 0.900) < 1e-4:
        sigs = base_sigs[:n_hi + 1].clone()
    else:
        # Smoothly extend High-Noise prefix down to exact Seko anchor 0.8333 ([1.0, 0.955, 0.905, 0.8333])
        sigs = torch.tensor([1.0, 0.955, 0.905, target_end_sigma], device=dev, dtype=torch.float32)
    z_t = z0.to(dev).clone()
    hist = SolverHistoryV2()
    dit_sec = 0.0
    for k in range(len(sigs) - 1):
        s_cur, s_nxt = sigs[k], sigs[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        if gs <= 1.0:
            vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
            vu = vc
        else:
            vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
        dit_sec += dt
        eid_t = torch.zeros((1,), device=dev, dtype=torch.float32)
        z_t, v_act, sg_new, v_cfg = v21_solver.step_velocity(
            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
            expert_id=eid_t, guidance_scale=gs,
            v_hist=hist.v_hist, veff_hist=hist.veff_hist,
            h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
        )
        hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 0, sg_new, max_his=3)
    v21_solver.to("cpu")
    return z_t.cpu(), dit_sec


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Hybrid-Cal] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    cases = [
        dict(id="s1_labcoat_vert_352x640_17f", seq="lab-coat", width=352, height=640, frames=17, seed=42, offload=5, has_t40=True,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_vert_352x640_17f", seq="parkour", width=352, height=640, frames=17, seed=43, offload=5, has_t40=True,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
        dict(id="s2_labcoat_vert_480x832_65f_crop", seq="lab-coat", width=480, height=832, frames=65, seed=42, offload=12, has_t40=False,
             prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory."),
    ]

    ck_v21 = torch.load(CKPT_V21_FULL, map_location="cpu", weights_only=False)
    v21_solver = NeDODualExpertODESolverV2(**ck_v21["model_kwargs"]).eval()
    v21_solver.load_state_dict(ck_v21["state_dict"], strict=True)

    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    prompt_embs = eng.encode_prompts(list(dict.fromkeys([c["prompt"] for c in cases] + [DEFAULT_NEG_PROMPT])))
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache, z0_cache = {}, {}
    for c in cases:
        cid = c["id"]
        raw = Image.open(DAVIS_DIR / c["seq"] / "00000.jpg").convert("RGB")
        cond_cache[cid] = eng.prepare_i2v_condition(fit_image(raw, c["width"], c["height"], "crop"), c["height"], c["width"], c["frames"]).cpu()
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        T_lat = (c["frames"] - 1) // 4 + 1
        z0_cache[cid] = torch.randn((1, 16, T_lat, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    mgr = DynamicBlockOffloadManager("cuda:0")
    hi_cache = {c["id"]: {} for c in cases}

    # --- Phase 1: High-Noise ---
    print("\n================ CAL PHASE 1: HIGH-NOISE ================", flush=True)
    expert_hi = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, max(5, c["offload"] - 2), mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [High Undist] {cid}...", flush=True)
        for key, gs, end_s in [
            ("cfg35_s900", 3.5, 0.900),
            ("cfg25_s900", 2.5, 0.900),
            ("cfg20_s900", 2.0, 0.900),
            ("cfg18_s900", 1.8, 0.900),
            ("cfg10_s900", 1.0, 0.900),
            ("cfg20_s833", 2.0, 0.8333333),
        ]:
            hi_cache[cid][key] = run_v21_high_custom_gs(expert_hi, v21_solver, z0_cache[cid], cond_dev, pe_dev, ne_dev, gs=gs, target_end_sigma=end_s)
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()

    # Full Lightning 4st High ref
    mgr.detach()
    attach_lora_to_fp8_expert(expert_hi, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"), strength=1.0)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        sched = make_unipc(4, device="cuda:0", flow_shift=5.0)
        z_t = z0_cache[cid].to("cuda:0").clone()
        dt_acc = 0.0
        for k in range(2):
            t_k = sched.timesteps[k]
            vc, dt = run_1nfe(expert_hi, z_t, cond_dev, float(t_k.item()), pe_dev)
            dt_acc += dt
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
        hi_cache[cid]["full_ltx"] = (z_t.cpu(), dt_acc, sched)
        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_hi
    gc.collect()
    torch.cuda.empty_cache()

    # --- Phase 2: Low-Noise Lightning LoRA (dynamically sweeping strength = 1.0, 0.7, 0.6 at CFG=1.0!) ---
    print("\n================ CAL PHASE 2: LOW-NOISE (CFG=1.0, DYNAMIC STRENGTH) ================", flush=True)
    expert_lo = load_wan22_a14b_fp8_expert(eng.low_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    attach_lora_to_fp8_expert(expert_lo, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"), strength=1.0)

    SIG_LO_900 = [0.900, 0.650, 0.0]
    SIG_LO_833 = [0.8333333, 0.625, 0.0]
    final_lats = {c["id"]: {} for c in cases}

    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_lo, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [Low Lightning] {cid}...", flush=True)

        # 1) Full LTX 4st (strength=1.0)
        set_lora_strength(expert_lo, 1.0)
        zm, dth, sched = hi_cache[cid]["full_ltx"]
        sched.model_outputs = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        sched.timestep_list = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to("cuda:0")
        sched.sigmas = sched.sigmas.to("cuda:0")
        sched.timesteps = sched.timesteps.to("cuda:0")
        z_t = zm.to("cuda:0").clone()
        dtl = 0.0
        for k in range(2, 4):
            t_k = sched.timesteps[k]
            vc, dt = run_1nfe(expert_lo, z_t, cond_dev, float(t_k.item()), pe_dev)
            dtl += dt
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        final_lats[cid]["full_ltx_4st"] = (z_t.cpu(), dth + dtl, 4)

        # 2-7) Calibrated Hybrid sweeps (ALL Low-Noise strictly at CFG=1.0!)
        hyb_specs = [
            ("hyb_cfg35_str10_s900", "cfg35_s900", 1.0, SIG_LO_900, 8),
            ("hyb_cfg18_str10_s900", "cfg18_s900", 1.0, SIG_LO_900, 8),
            ("hyb_cfg20_str07_s900", "cfg20_s900", 0.7, SIG_LO_900, 8),
            ("hyb_cfg25_str06_s900", "cfg25_s900", 0.6, SIG_LO_900, 8),
            ("hyb_cfg20_str10_s833", "cfg20_s833", 1.0, SIG_LO_833, 8),
            ("hyb_cfg10_str10_s900", "cfg10_s900", 1.0, SIG_LO_900, 5),
        ]
        for mname, hkey, lstr, lsig, nfe in hyb_specs:
            set_lora_strength(expert_lo, lstr)
            zm, dth = hi_cache[cid][hkey]
            zo, dtl = run_ltx_low_unipc(expert_lo, lsig, zm, cond_dev, pe_dev)
            final_lats[cid][mname] = (zo, dth + dtl, nfe)

        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_lo
    gc.collect()
    torch.cuda.empty_cache()

    # --- Decode & Score ---
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    results = {"gpu": gpu_name, "cases": {}}

    for c in cases:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        print(f"\n[EVAL] {cid} ({W}x{H}, {F_num}f)", flush=True)
        ref_lat = torch.load(TEACHER_CACHE_DIR / f"{cid}_teacher40.pt", map_location="cpu", weights_only=False)["z_t"] if c["has_t40"] else None
        ref_vid = eng.decode_video(ref_lat.to("cuda:0")) if ref_lat is not None else None
        ref_flows = compute_physics_metrics(ref_vid, None)[1] if ref_vid is not None else None
        ref_ehf = radial_psd_and_ehf(ref_vid)["e_hf"] if ref_vid is not None else None

        decoded = {}
        case_res = {"methods": {}}
        for mname, (lat, dt_s, nfe) in final_lats[cid].items():
            vid = eng.decode_video(lat.to("cuda:0"))
            decoded[mname] = vid
            intr = compute_video_intrinsic_artifacts(vid)
            psd = radial_psd_and_ehf(vid)
            phys, _ = compute_physics_metrics(vid, ref_flows)
            entry = {"nfe": nfe, "dit_sec": round(dt_s, 1), "e_hf": psd["e_hf"], **intr, **phys}
            if ref_vid is not None:
                pw = compute_pairwise_metrics(vid, ref_vid, lat, ref_lat, vgg)
                entry.update(pw)
                entry["e_hf_ratio"] = round(psd["e_hf"] / max(ref_ehf, 1e-6), 3)
                print(
                    f"  {mname:22s} | NFE={nfe} | fdiff={intr['fdiff_mean']:5.2f} | FlowCorr={phys['flow_corr_vs_t40']:.3f} Jerk={phys['flow_jerk']:5.2f} Warp={phys['warp_err']:5.2f} | "
                    f"shRet={intr['sharp_retention']:.2f} E_HF/T40={entry['e_hf_ratio']:.3f} | PSNR={pw['psnr_mean']:5.2f} VGG={pw['vgg_dist']:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"  {mname:22s} | NFE={nfe} dit={dt_s:5.1f}s | fdiff={intr['fdiff_mean']:5.2f} | Jerk={phys['flow_jerk']:5.2f} (rel={phys['rel_jerk']:.2f}) Warp={phys['warp_err']:5.2f} | "
                    f"shRet={intr['sharp_retention']:.2f} E_HF={psd['e_hf']:.4f} HB={intr['hband_mean']:.2f}",
                    flush=True,
                )
            case_res["methods"][mname] = entry

        rows = []
        if ref_vid is not None:
            rows.append(("Teacher 40st (80 NFE)", ref_vid))
        for k_row, lbl in [
            ("full_ltx_4st", "Full LTX 4st (4 NFE)"),
            ("hyb_cfg35_str10_s900", "Old Hyb CFG3.5 s=1.0 @.90"),
            ("hyb_cfg18_str10_s900", "CalA: CFG1.8 s=1.0 @.90"),
            ("hyb_cfg20_str07_s900", "CalB: CFG2.0 s=0.7 @.90"),
            ("hyb_cfg25_str06_s900", "CalC: CFG2.5 s=0.6 @.90"),
            ("hyb_cfg20_str10_s833", "CalD: CFG2.0 s=1.0 @.833"),
            ("hyb_cfg10_str10_s900", "CalE: CFG1.0 s=1.0 @.90 (5NFE)"),
        ]:
            m = case_res["methods"][k_row]
            rows.append((f"{lbl}\nfd={m['fdiff_mean']:.1f} sh={m['sharp_retention']:.2f}", decoded[k_row]))
        sp = OUT_DIR / f"val4080_hybcal_{cid}.png"
        save_comparison_grid(sp, f"Calibrated Hybrid Handoff Sweep: {cid} ({W}x{H}, {F_num}f)", rows)
        case_res["strip_png"] = sp.name
        results["cases"][cid] = case_res

    results["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Calibrated Hybrid Handoff Sweep finished in {results['elapsed_min']} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
