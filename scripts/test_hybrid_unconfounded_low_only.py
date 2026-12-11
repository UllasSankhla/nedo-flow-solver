#!/usr/bin/env python3
"""Unconfounded Hybrid Low-Noise-Only Sweep on RTX 4080 (~2.5-3.5 min):
Fixes High-Noise STRICTLY at Undistilled NeDO v2.1 CFG=3.5 -> sigma=0.900 (run ONCE per scene!),
and sweeps ONLY Low-Noise Lightning (strictly CFG=1.0, 2 steps [0.900, 0.650, 0.0]):

  1. full_ltx_4st   (Matched Full Lightning LoRA High+Low, UniPC, CFG=1.0, 4 NFEs)
  2. hyb_s100_unipc (High CFG=3.5 -> Low LoRA s=1.00, UniPC, 8 NFEs — current Hybrid baseline)
  3. hyb_s100_euler (High CFG=3.5 -> Low LoRA s=1.00, Euler, 8 NFEs — tests UniPC boundary overshoot)
  4. hyb_s075_unipc (High CFG=3.5 -> Low LoRA s=0.75, UniPC, 8 NFEs)
  5. hyb_s075_euler (High CFG=3.5 -> Low LoRA s=0.75, Euler, 8 NFEs)
  6. hyb_s050_unipc (High CFG=3.5 -> Low LoRA s=0.50, UniPC, 8 NFEs)
  7. hyb_s030_unipc (High CFG=3.5 -> Low LoRA s=0.30, UniPC, 8 NFEs)

Scenes:
  - s1_labcoat_vert_352x640_17f      (vertical 9:16 + cached Teacher 40st)
  - s1_parkour_vert_352x640_17f      (fast motion 9:16 + cached Teacher 40st)
  - s2_labcoat_vert_480x832_65f_crop (long 4s 65f vertical)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2
from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_LIGHTNING_LORA_DIR,
    DEFAULT_NEG_PROMPT,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.analyze_hybrid_physics_4080 import compute_physics_metrics
from scripts.build_granularity_curvature_frontier import radial_psd_and_ehf
from scripts.phaseA_lightning_validation_4080 import run_1nfe
from scripts.test_hybrid_calibrated_handoff_4080 import run_v21_high_custom_gs, set_lora_strength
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
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc

OUT_JSON = OUT_DIR / "wan22_a14b_hybrid_unconfounded_low_only.json"


@torch.no_grad()
def run_ltx_low_euler(expert, sigmas_lo: list[float], z_mid: torch.Tensor, cond_dev, pe_dev):
    """Pure 1st-order Flow-Matching Euler over Low-Noise Lightning (zero multistep overshoot)."""
    dev = cond_dev.device
    z_t = z_mid.to(dev).float().clone()
    dit_sec = 0.0
    for k in range(len(sigmas_lo) - 1):
        s_cur = float(sigmas_lo[k])
        s_nxt = float(sigmas_lo[k + 1])
        t_sc = s_cur * 1000.0
        vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
        dit_sec += dt
        z_t = z_t + (s_nxt - s_cur) * vc.float()
    return z_t.cpu(), dit_sec


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Hybrid-Unconf] Running on GPU 0: {gpu_name}", flush=True)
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

    # --- Phase 1: High-Noise (STRICTLY CFG=3.5 ONCE per scene + Full LTX 4st ref) ---
    print("\n================ UNCONFOUNDED PHASE 1: HIGH-NOISE (FIXED CFG=3.5) ================", flush=True)
    expert_hi = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, max(5, c["offload"] - 2), mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [High Undist NeDO v2.1 CFG=3.5 -> 0.900] {cid}...", flush=True)
        hi_cache[cid]["cfg35_s900"] = run_v21_high_custom_gs(
            expert_hi, v21_solver, z0_cache[cid], cond_dev, pe_dev, ne_dev, gs=3.5, target_end_sigma=0.900
        )
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()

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

    # --- Phase 2: Low-Noise Lightning ONLY Sweep (CFG=1.0, [0.900, 0.650, 0.0]) ---
    print("\n================ UNCONFOUNDED PHASE 2: LOW-NOISE SWEEP (CFG=1.0) ================", flush=True)
    expert_lo = load_wan22_a14b_fp8_expert(eng.low_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    attach_lora_to_fp8_expert(expert_lo, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"), strength=1.0)

    SIG_LO_900 = [0.900, 0.650, 0.0]
    final_lats = {c["id"]: {} for c in cases}

    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_lo, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [Low Sweep] {cid}...", flush=True)

        # 1) Full LTX 4st baseline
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

        # 2-7) Unconfounded Low-Noise-Only Sweep (exact same High CFG=3.5 latent!)
        zm_hi, dth_hi = hi_cache[cid]["cfg35_s900"]
        low_specs = [
            ("hyb_s100_unipc", 1.00, "unipc"),
            ("hyb_s100_euler", 1.00, "euler"),
            ("hyb_s075_unipc", 0.75, "unipc"),
            ("hyb_s075_euler", 0.75, "euler"),
            ("hyb_s050_unipc", 0.50, "unipc"),
            ("hyb_s030_unipc", 0.30, "unipc"),
        ]
        for mname, lstr, sampler in low_specs:
            set_lora_strength(expert_lo, lstr)
            if sampler == "unipc":
                zo, dtl = run_ltx_low_unipc(expert_lo, SIG_LO_900, zm_hi, cond_dev, pe_dev)
            else:
                zo, dtl = run_ltx_low_euler(expert_lo, SIG_LO_900, zm_hi, cond_dev, pe_dev)
            final_lats[cid][mname] = (zo, dth_hi + dtl, 8)

        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_lo
    gc.collect()
    torch.cuda.empty_cache()

    # --- Decode & Score ---
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    results = {"gpu": gpu_name, "high_cfg_fixed": 3.5, "low_cfg_fixed": 1.0, "cases": {}}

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
                    f"  {mname:16s} | NFE={nfe} | fdiff={intr['fdiff_mean']:5.2f} | FlowCorr={phys['flow_corr_vs_t40']:.3f} Jerk={phys['flow_jerk']:5.2f} Warp={phys['warp_err']:5.2f} | "
                    f"shRet={intr['sharp_retention']:.2f} E_HF/T40={entry['e_hf_ratio']:.3f} | PSNR={pw['psnr_mean']:5.2f} VGG={pw['vgg_dist']:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"  {mname:16s} | NFE={nfe} dit={dt_s:5.1f}s | fdiff={intr['fdiff_mean']:5.2f} | Jerk={phys['flow_jerk']:5.2f} (rel={phys['rel_jerk']:.2f}) Warp={phys['warp_err']:5.2f} | "
                    f"shRet={intr['sharp_retention']:.2f} E_HF={psd['e_hf']:.4f} HB={intr['hband_mean']:.2f}",
                    flush=True,
                )
            case_res["methods"][mname] = entry

        rows = []
        if ref_vid is not None:
            rows.append(("Teacher 40st (80 NFE)", ref_vid))
        for k_row, lbl in [
            ("full_ltx_4st", "Full LTX 4st UniPC (4 NFE)"),
            ("hyb_s100_unipc", "Hyb CFG3.5 -> LoRA s=1.00 UniPC"),
            ("hyb_s100_euler", "Hyb CFG3.5 -> LoRA s=1.00 Euler"),
            ("hyb_s075_unipc", "Hyb CFG3.5 -> LoRA s=0.75 UniPC"),
            ("hyb_s075_euler", "Hyb CFG3.5 -> LoRA s=0.75 Euler"),
            ("hyb_s050_unipc", "Hyb CFG3.5 -> LoRA s=0.50 UniPC"),
            ("hyb_s030_unipc", "Hyb CFG3.5 -> LoRA s=0.30 UniPC"),
        ]:
            m = case_res["methods"][k_row]
            rows.append((f"{lbl}\nfd={m['fdiff_mean']:.1f} sh={m['sharp_retention']:.2f}", decoded[k_row]))
        sp = OUT_DIR / f"val4080_hyb_unconf_{cid}.png"
        save_comparison_grid(sp, f"Unconfounded Hybrid Low-Only Sweep (High CFG=3.5 fixed): {cid} ({W}x{H}, {F_num}f)", rows)
        case_res["strip_png"] = sp.name
        results["cases"][cid] = case_res

    results["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Unconfounded Hybrid Low-Only Sweep finished in {results['elapsed_min']} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
