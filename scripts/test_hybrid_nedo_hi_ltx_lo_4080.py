#!/usr/bin/env python3
"""Zero-Training A/B Validation of Hybrid Architecture on RTX 4080:
  High-Noise (Undistilled CFG=3.5 + NeDO v2.1 or UniPC)  -->  Low-Noise (Lightning LoRA CFG=1.0, 1 NFE/step!)

Tests whether combining Undistilled High-Noise (natural physics, negative-prompt CFG=3.5, zero DMD motion shift)
with Lossless BF16 Lightning LoRA Low-Noise (crisp faces/textures at 1 NFE/step) gets the best of both worlds!

2-Swap Phase-Batched (~5-6 min total on RTX 4080) across 4 flagship scenes:
  1. s1_labcoat_land_640x352_17f      (slow 16:9)          + cached Teacher 40st
  2. s1_labcoat_vert_352x640_17f      (vertical 9:16)      + cached Teacher 40st
  3. s1_parkour_vert_352x640_17f      (fast motion 9:16)   + cached Teacher 40st
  4. s2_labcoat_vert_480x832_65f_crop (long 65f 9:16)

Methods compared:
  - teacher_40            (80 NFE, cached Undistilled Teacher — ground-truth physics & quality)
  - full_ltx_4st_unipc    (4 NFE: Full Lightning LoRA High + Low — baseline)
  - hyb_v21_3hi_2lo       (8 NFE: Undist NeDO v2.1 High 3st -> LTX Low UniPC 2st [0.900, 0.650, 0.0])
  - hyb_v21_3hi_3lo       (9 NFE: Undist NeDO v2.1 High 3st -> LTX Low UniPC 3st [0.900, 0.789, 0.577, 0.0])
  - hyb_v21_3hi_4lo       (10 NFE: Undist NeDO v2.1 High 3st -> LTX Low UniPC 4st [0.900, 0.830, 0.720, 0.517, 0.0])
  - hyb_unipc_2hi833_2lo  (6 NFE: Undist UniPC High 2st [1.0, 0.9375 -> 0.8333] -> LTX Low UniPC 2st [0.8333, 0.625, 0.0] exact Seko anchors!)
  - hyb_unipc_3hi_2lo     (8 NFE ablation: Undist UniPC High 3st -> LTX Low UniPC 2st [0.900, 0.650, 0.0])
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
from scripts.build_granularity_curvature_frontier import radial_psd_and_ehf
from scripts.phaseA_lightning_validation_4080 import make_custom_unipc, run_1nfe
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

CKPT_V21_FULL = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_offline.pt"
TEACHER_CACHE_DIR = Path("/mnt/disk2/deflow/data/wan22_phaseA_teacher_cache")
OUT_JSON = OUT_DIR / "wan22_a14b_hybrid_nedo_hi_ltx_lo.json"


def make_low_sigmas(start_sigma: float, n_lo: int, shift: float = 5.0) -> list[float]:
    """Flow-shift schedule descending smoothly from start_sigma to 0.0 in n_lo steps."""
    t_start = start_sigma / (shift - (shift - 1.0) * start_sigma)
    ts = np.linspace(t_start, 0.0, n_lo + 1)
    sigs = [(shift * t) / (1.0 + (shift - 1.0) * t) if t > 0 else 0.0 for t in ts]
    sigs[0] = float(start_sigma)
    sigs[-1] = 0.0
    return [float(x) for x in sigs]


@torch.no_grad()
def run_undist_v21_high(expert, v21_solver: NeDODualExpertODESolverV2, z0: torch.Tensor, cond_dev, pe_dev, ne_dev):
    dev = cond_dev.device
    v21_solver.to(dev)
    sigmas = v21_solver.sigma_sched.get_sigmas().to(dev, dtype=torch.float32)
    n_hi = v21_solver.sigma_sched.n_hi  # 3 steps: [1.0, ~0.97, ~0.938] -> 0.900
    z_t = z0.to(dev).clone()
    hist = SolverHistoryV2()
    dit_sec = 0.0
    for k in range(n_hi):
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
        dit_sec += dt
        eid_t = torch.zeros((1,), device=dev, dtype=torch.float32)
        z_t, v_act, sg_new, v_cfg = v21_solver.step_velocity(
            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
            expert_id=eid_t, guidance_scale=3.5,
            v_hist=hist.v_hist, veff_hist=hist.veff_hist,
            h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
        )
        hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 0, sg_new, max_his=3)
    v21_solver.to("cpu")
    return z_t.cpu(), dit_sec


@torch.no_grad()
def run_undist_unipc_high(expert, sigmas_hi: list[float], z0: torch.Tensor, cond_dev, pe_dev, ne_dev):
    dev = cond_dev.device
    # Use custom UniPC over the exact high-noise prefix (last entry is handoff sigma, e.g. 0.900 or 0.8333)
    sched = make_custom_unipc(sigmas_hi, device=dev)
    z_t = z0.to(dev).clone()
    dit_sec = 0.0
    for k in range(len(sigmas_hi) - 1):
        t_k = sched.timesteps[k]
        t_sc = float(t_k.item())
        vc, vu, dt = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
        dit_sec += dt
        v_cfg = vu + 3.5 * (vc - vu)
        z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
    return z_t.cpu(), dit_sec


@torch.no_grad()
def run_ltx_low_unipc(expert, sigmas_lo: list[float], z_mid: torch.Tensor, cond_dev, pe_dev):
    dev = cond_dev.device
    sched = make_custom_unipc(sigmas_lo, device=dev)
    z_t = z_mid.to(dev).clone()
    dit_sec = 0.0
    for k in range(len(sigmas_lo) - 1):
        t_k = sched.timesteps[k]
        t_sc = float(t_k.item())
        vc, dt = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
        dit_sec += dt
        z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
    return z_t.cpu(), dit_sec


def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Hybrid-Val] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    cases = [
        dict(id="s1_labcoat_land_640x352_17f", seq="lab-coat", width=640, height=352, frames=17, seed=42, offload=5, has_t40=True,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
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
    v21_hi_sigs = [float(x) for x in v21_solver.sigma_sched.get_sigmas()[:v21_solver.sigma_sched.n_hi + 1]]
    print(f"[Hybrid-Val] NeDO v2.1 High sigmas: {[round(x, 4) for x in v21_hi_sigs]}", flush=True)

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

    # Store High-Noise handoff latents per scene (shared across Low-Noise variants so High runs ONLY ONCE per prefix!)
    hi_cache = {c["id"]: {} for c in cases}
    mgr = DynamicBlockOffloadManager("cuda:0")

    # ==================== PHASE 1: HIGH-NOISE EXPERT ====================
    print("\n================ HYBRID PHASE 1: HIGH-NOISE ================", flush=True)
    expert_hi = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)

    # 1A) Undistilled High-Noise prefixes (NO LoRA!)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, max(3, c["offload"] - 2), mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [High Undist] {cid}...", flush=True)
        z_v21, dt_v21 = run_undist_v21_high(expert_hi, v21_solver, z0_cache[cid], cond_dev, pe_dev, ne_dev)
        z_u3, dt_u3 = run_undist_unipc_high(expert_hi, v21_hi_sigs, z0_cache[cid], cond_dev, pe_dev, ne_dev)
        z_u2_833, dt_u2_833 = run_undist_unipc_high(expert_hi, [1.0, 0.9375, 0.8333333], z0_cache[cid], cond_dev, pe_dev, ne_dev)
        hi_cache[cid]["v21_3hi"] = (z_v21, dt_v21)
        hi_cache[cid]["unipc_3hi"] = (z_u3, dt_u3)
        hi_cache[cid]["unipc_2hi_833"] = (z_u2_833, dt_u2_833)
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()

    # 1B) Attach High-Noise Lightning LoRA ONLY for Full-Lightning 4st reference!
    mgr.detach()
    attach_lora_to_fp8_expert(expert_hi, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"), strength=1.0)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [High Full-LTX Ref] {cid}...", flush=True)
        sched = make_unipc(4, device="cuda:0", flow_shift=5.0)
        z_t = z0_cache[cid].to("cuda:0").clone()
        dt_acc = 0.0
        for k in range(2):
            t_k = sched.timesteps[k]
            vc, dt = run_1nfe(expert_hi, z_t, cond_dev, float(t_k.item()), pe_dev)
            dt_acc += dt
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        # Move scheduler state to CPU for seamless Low-Noise continuation
        sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
        hi_cache[cid]["full_ltx_4st"] = (z_t.cpu(), dt_acc, sched)
        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_hi
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== PHASE 2: LOW-NOISE EXPERT (WITH LIGHTNING LoRA) ====================
    print("\n================ HYBRID PHASE 2: LOW-NOISE (LIGHTNING LoRA) ================", flush=True)
    expert_lo = load_wan22_a14b_fp8_expert(eng.low_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    attach_lora_to_fp8_expert(expert_lo, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"), strength=1.0)

    SIG_LO_2_900 = [0.900, 0.650, 0.0]
    SIG_LO_3_900 = make_low_sigmas(0.900, 3, 5.0)
    SIG_LO_4_900 = make_low_sigmas(0.900, 4, 5.0)
    SIG_LO_2_833 = [0.8333333, 0.625, 0.0]

    final_lats = {c["id"]: {} for c in cases}
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_lo, c["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        print(f"  [Low Lightning] {cid}...", flush=True)

        # Full Lightning 4st UniPC reference
        z_mid, dt_hi, sched = hi_cache[cid]["full_ltx_4st"]
        sched.model_outputs = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        sched.timestep_list = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to("cuda:0")
        sched.sigmas = sched.sigmas.to("cuda:0")
        sched.timesteps = sched.timesteps.to("cuda:0")
        z_t = z_mid.to("cuda:0").clone()
        dt_lo = 0.0
        for k in range(2, 4):
            t_k = sched.timesteps[k]
            vc, dt = run_1nfe(expert_lo, z_t, cond_dev, float(t_k.item()), pe_dev)
            dt_lo += dt
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        final_lats[cid]["full_ltx_4st_unipc"] = (z_t.cpu(), dt_hi + dt_lo, 4)

        # Hybrid 1: NeDO v2.1 High (3st, 6 NFE) -> LTX Low (2st, 2 NFE) = 8 NFEs
        zm, dth = hi_cache[cid]["v21_3hi"]
        zo, dtl = run_ltx_low_unipc(expert_lo, SIG_LO_2_900, zm, cond_dev, pe_dev)
        final_lats[cid]["hyb_v21_3hi_2lo"] = (zo, dth + dtl, 8)

        # Hybrid 2: NeDO v2.1 High (3st, 6 NFE) -> LTX Low (3st, 3 NFE) = 9 NFEs
        zo, dtl = run_ltx_low_unipc(expert_lo, SIG_LO_3_900, zm, cond_dev, pe_dev)
        final_lats[cid]["hyb_v21_3hi_3lo"] = (zo, dth + dtl, 9)

        # Hybrid 3: NeDO v2.1 High (3st, 6 NFE) -> LTX Low (4st, 4 NFE) = 10 NFEs
        zo, dtl = run_ltx_low_unipc(expert_lo, SIG_LO_4_900, zm, cond_dev, pe_dev)
        final_lats[cid]["hyb_v21_3hi_4lo"] = (zo, dth + dtl, 10)

        # Hybrid 4 (ablation): Undist UniPC High (3st, 6 NFE) -> LTX Low (2st, 2 NFE) = 8 NFEs
        zm_u3, dth_u3 = hi_cache[cid]["unipc_3hi"]
        zo, dtl = run_ltx_low_unipc(expert_lo, SIG_LO_2_900, zm_u3, cond_dev, pe_dev)
        final_lats[cid]["hyb_unipc_3hi_2lo"] = (zo, dth_u3 + dtl, 8)

        # Hybrid 5 (exact Seko Low anchors): Undist UniPC High (2st -> 0.8333, 4 NFE) -> LTX Low (2st [0.8333, 0.625, 0], 2 NFE) = 6 NFEs!
        zm_u2, dth_u2 = hi_cache[cid]["unipc_2hi_833"]
        zo, dtl = run_ltx_low_unipc(expert_lo, SIG_LO_2_833, zm_u2, cond_dev, pe_dev)
        final_lats[cid]["hyb_unipc_2hi833_2lo"] = (zo, dth_u2 + dtl, 6)

        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_lo
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== DECODE & SCORE ====================
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    results = {"gpu": gpu_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}

    for c in cases:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        print(f"\n[EVAL] {cid} ({W}x{H}, {F_num}f)", flush=True)
        ref_lat = torch.load(TEACHER_CACHE_DIR / f"{cid}_teacher40.pt", map_location="cpu", weights_only=False)["z_t"] if c["has_t40"] else None
        ref_vid = eng.decode_video(ref_lat.to("cuda:0")) if ref_lat is not None else None

        decoded = {}
        case_res = {"width": W, "height": H, "frames": F_num, "methods": {}}
        for mname, (lat, dt_s, nfe) in final_lats[cid].items():
            vid = eng.decode_video(lat.to("cuda:0"))
            decoded[mname] = vid
            intr = compute_video_intrinsic_artifacts(vid)
            psd = radial_psd_and_ehf(vid)
            entry = {"nfe": nfe, "dit_sec": round(dt_s, 2), "e_hf": psd["e_hf"], **intr}
            if ref_vid is not None:
                pw = compute_pairwise_metrics(vid, ref_vid, lat, ref_lat, vgg)
                entry.update(pw)
                print(
                    f"  {mname:22s} | NFE={nfe:2d} dit={dt_s:5.1f}s | vsT40: RMSE={pw['lat_rmse']:.3f} PSNR={pw['psnr_mean']:5.2f} minP={pw['psnr_min']:5.2f} VGG={pw['vgg_dist']:.3f} | "
                    f"shRet={intr['sharp_retention']:.2f} E_HF={psd['e_hf']:.4f} HB={intr['hband_mean']:.2f} flk={pw['temp_flicker_err']:.2f}",
                    flush=True,
                )
            else:
                print(
                    f"  {mname:22s} | NFE={nfe:2d} dit={dt_s:5.1f}s | shRet={intr['sharp_retention']:.2f} E_HF={psd['e_hf']:.4f} HB={intr['hband_mean']:.2f} fdiff={intr['fdiff_mean']:.2f}",
                    flush=True,
                )
            case_res["methods"][mname] = entry

        rows = []
        if ref_vid is not None:
            rows.append(("Teacher 40st (80 NFE)", ref_vid))
        for k_row, lbl in [
            ("full_ltx_4st_unipc", "Full LTX 4st (4 NFE)"),
            ("hyb_unipc_2hi833_2lo", "Hyb UniPC 2Hi+2Lo (6 NFE)"),
            ("hyb_unipc_3hi_2lo", "Hyb UniPC 3Hi+2Lo (8 NFE)"),
            ("hyb_v21_3hi_2lo", "Hyb NeDOv2.1 3Hi+2Lo (8 NFE)"),
            ("hyb_v21_3hi_3lo", "Hyb NeDOv2.1 3Hi+3Lo (9 NFE)"),
            ("hyb_v21_3hi_4lo", "Hyb NeDOv2.1 3Hi+4Lo (10 NFE)"),
        ]:
            m = case_res["methods"][k_row]
            if ref_vid is not None:
                rows.append((f"{lbl}\nP={m['psnr_mean']:.1f} V={m['vgg_dist']:.2f}", decoded[k_row]))
            else:
                rows.append((f"{lbl}\n{m['dit_sec']:.0f}s sh={m['sharp_retention']:.2f}", decoded[k_row]))
        sp = OUT_DIR / f"val4080_hybrid_{cid}.png"
        save_comparison_grid(sp, f"Hybrid (Undistilled High + Lightning Low) A/B: {cid} ({W}x{H}, {F_num}f)", rows)
        case_res["strip_png"] = sp.name
        results["cases"][cid] = case_res

    results["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Hybrid validation complete in {results['elapsed_min']} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
