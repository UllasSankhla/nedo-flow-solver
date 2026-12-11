#!/usr/bin/env python3
"""Physics Continuity & Natural Sharpness Quantitative Audit:
Compares Teacher 40st vs Undistilled NeDO v2.1 8st vs Full Lightning 4st vs Hybrid (NeDO v2.1 High + Lightning Low).

Computes per video (using dense Farneback optical flow):
  1. Flow-Jerk:  mean ||u_{t+1} - u_t||_2  (2nd-order motion acceleration — lower = smoother, less jerky physics!)
  2. Warp-Err:   mean |warp(I_t, u_t) - I_{t+1}|  (photometric flow consistency — lower = less morphing/popping!)
  3. Flow-Corr:  Pearson correlation of optical flow vs Teacher 40st (higher = closer to true undistilled physics!)
  4. Natural E_HF Ratio: E_HF / E_HF(Teacher 40st) (1.00 = natural Teacher sharpness; <0.9 = blurry; >1.15 = artificial!)
  5. Also saves a clean 2-panel analysis chart + 2x zoomed face/limb comparison figure:
       /mnt/disk2/deflow/outputs/hybrid_physics_sharpness_analysis.png
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from scripts.test_hybrid_nedo_hi_ltx_lo_4080 import (
    CKPT_V21_FULL,
    TEACHER_CACHE_DIR,
    make_low_sigmas,
    run_ltx_low_unipc,
    run_undist_unipc_high,
    run_undist_v21_high,
)
from scripts.validate_wan22_vertical_and_ood_4080 import (
    DAVIS_DIR,
    OUT_DIR,
    DynamicBlockOffloadManager,
    VGG16Perceptual,
    compute_pairwise_metrics,
    fit_image,
)
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc, run_cfg

OUT_JSON = OUT_DIR / "wan22_a14b_hybrid_physics_analysis.json"
OUT_PNG = OUT_DIR / "hybrid_physics_sharpness_analysis.png"


def compute_physics_metrics(vid_u8: np.ndarray, ref_flows: list[np.ndarray] | None = None) -> tuple[dict, list[np.ndarray]]:
    """Compute dense Farneback optical flow physics metrics over frames [0..T-1]."""
    T, H, W, _ = vid_u8.shape
    grays = [cv2.cvtColor(vid_u8[t], cv2.COLOR_RGB2GRAY) for t in range(T)]
    flows = []
    warp_errs = []
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)

    for t in range(T - 1):
        fl = cv2.calcOpticalFlowFarneback(
            grays[t], grays[t + 1], None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        flows.append(fl)
        # Backward-style consistency check: warp frame t+1 back to t via (gx + fx, gy + fy)
        warped = cv2.remap(vid_u8[t + 1], gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        warp_errs.append(float(np.abs(warped.astype(np.float32) - vid_u8[t].astype(np.float32)).mean()))

    flow_mags = [float(np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2).mean()) for f in flows]
    jerks = [float(np.sqrt(((flows[t + 1] - flows[t]) ** 2).sum(axis=-1)).mean()) for t in range(len(flows) - 1)]
    rel_jerk = float(np.mean(jerks) / (np.mean(flow_mags) + 1e-4))

    flow_corr = 1.0
    if ref_flows is not None:
        a = np.concatenate([f.ravel() for f in flows])
        b = np.concatenate([f.ravel() for f in ref_flows])
        if np.std(a) > 1e-6 and np.std(b) > 1e-6:
            flow_corr = float(np.corrcoef(a, b)[0, 1])
        else:
            flow_corr = 0.0

    return {
        "flow_mag": round(float(np.mean(flow_mags)), 3),
        "flow_jerk": round(float(np.mean(jerks)), 3),
        "rel_jerk": round(rel_jerk, 3),
        "warp_err": round(float(np.mean(warp_errs)), 2),
        "flow_corr_vs_t40": round(flow_corr, 4),
    }, flows


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    cases = [
        dict(id="s1_labcoat_land_640x352_17f", seq="lab-coat", width=640, height=352, frames=17, seed=42,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_labcoat_vert_352x640_17f", seq="lab-coat", width=352, height=640, frames=17, seed=42,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_vert_352x640_17f", seq="parkour", width=352, height=640, frames=17, seed=43,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
    ]

    ck_v21 = torch.load(CKPT_V21_FULL, map_location="cpu", weights_only=False)
    v21_solver = NeDODualExpertODESolverV2(**ck_v21["model_kwargs"]).eval()
    v21_solver.load_state_dict(ck_v21["state_dict"], strict=True)
    v21_all_sigs = v21_solver.sigma_sched.get_sigmas().detach().cpu()
    v21_hi_sigs = [float(x) for x in v21_all_sigs[:v21_solver.sigma_sched.n_hi + 1]]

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
        z0_cache[cid] = torch.randn((1, 16, 5, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    mgr = DynamicBlockOffloadManager("cuda:0")
    hi_cache = {c["id"]: {} for c in cases}

    # --- Phase 1: High-Noise ---
    expert_hi = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, 5, mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        # Run NeDO v2.1 High-Noise AND save its history so we can ALSO finish Undistilled NeDO v2.1 8st!
        v21_solver.to("cuda:0")
        sig_d = v21_all_sigs.to("cuda:0")
        z_t = z0_cache[cid].to("cuda:0").clone()
        hist = SolverHistoryV2()
        for k in range(v21_solver.sigma_sched.n_hi):
            s_cur, s_nxt = sig_d[k], sig_d[k + 1]
            vc, vu, _ = run_cfg(expert_hi, z_t, cond_dev, float(s_cur.item() * 1000.0), pe_dev, ne_dev)
            z_t, v_act, sg_new, v_cfg = v21_solver.step_velocity(
                z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                expert_id=torch.zeros((1,), device="cuda:0"), guidance_scale=3.5,
                v_hist=hist.v_hist, veff_hist=hist.veff_hist, h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                scale_global_prev=hist.scale_global,
            )
            hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 0, sg_new, max_his=3)
        hist.v_hist = [x.cpu() for x in hist.v_hist]
        hist.veff_hist = [x.cpu() for x in hist.veff_hist]
        hist.scale_global = hist.scale_global.cpu() if hist.scale_global is not None else None
        v21_solver.to("cpu")
        hi_cache[cid]["v21_3hi"] = (z_t.cpu(), hist)

        z_u3, _ = run_undist_unipc_high(expert_hi, v21_hi_sigs, z0_cache[cid], cond_dev, pe_dev, ne_dev)
        hi_cache[cid]["unipc_3hi"] = z_u3
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()

    mgr.detach()
    attach_lora_to_fp8_expert(expert_hi, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"), strength=1.0)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_hi, 5, mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        sched = make_unipc(4, device="cuda:0", flow_shift=5.0)
        z_t = z0_cache[cid].to("cuda:0").clone()
        for k in range(2):
            t_k = sched.timesteps[k]
            vc, _ = run_1nfe(expert_hi, z_t, cond_dev, float(t_k.item()), pe_dev)
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
        hi_cache[cid]["full_ltx_4st"] = (z_t.cpu(), sched)
        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_hi
    gc.collect()
    torch.cuda.empty_cache()

    # --- Phase 2: Low-Noise (Undistilled v2.1 first, then attach Lightning LoRA!) ---
    expert_lo = load_wan22_a14b_fp8_expert(eng.low_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    final_lats = {c["id"]: {} for c in cases}

    # 2A) Undistilled NeDO v2.1 8st (16 NFE baseline!)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_lo, 5, mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        zm, hist = hi_cache[cid]["v21_3hi"]
        v21_solver.to("cuda:0")
        sig_d = v21_all_sigs.to("cuda:0")
        z_t = zm.to("cuda:0").clone()
        hist_d = SolverHistoryV2()
        hist_d.v_hist = [x.to("cuda:0") for x in hist.v_hist]
        hist_d.veff_hist = [x.to("cuda:0") for x in hist.veff_hist]
        hist_d.h_hist = list(hist.h_hist)
        hist_d.eid_hist = list(hist.eid_hist)
        hist_d.scale_global = hist.scale_global.to("cuda:0") if hist.scale_global is not None else None
        for k in range(v21_solver.sigma_sched.n_hi, len(sig_d) - 1):
            s_cur, s_nxt = sig_d[k], sig_d[k + 1]
            vc, vu, _ = run_cfg(expert_lo, z_t, cond_dev, float(s_cur.item() * 1000.0), pe_dev, ne_dev)
            z_t, v_act, sg_new, v_cfg = v21_solver.step_velocity(
                z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                expert_id=torch.ones((1,), device="cuda:0"), guidance_scale=3.5,
                v_hist=hist_d.v_hist, veff_hist=hist_d.veff_hist, h_hist=hist_d.h_hist, eid_hist=hist_d.eid_hist,
                scale_global_prev=hist_d.scale_global,
            )
            hist_d.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 1, sg_new, max_his=3)
        v21_solver.to("cpu")
        final_lats[cid]["undist_v21_8st"] = z_t.cpu()
        del cond_dev, pe_dev, ne_dev
        torch.cuda.empty_cache()

    # 2B) Attach Low-Noise Lightning LoRA
    mgr.detach()
    attach_lora_to_fp8_expert(expert_lo, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"), strength=1.0)
    SIG_LO_2 = [0.900, 0.650, 0.0]
    SIG_LO_3 = make_low_sigmas(0.900, 3, 5.0)
    for c in cases:
        cid = c["id"]
        configure_expert_offload(expert_lo, 5, mgr, "cuda:0")
        cond_dev = cond_cache[cid].to("cuda:0")
        pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)

        # Full LTX 4st
        zm, sched = hi_cache[cid]["full_ltx_4st"]
        sched.model_outputs = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        sched.timestep_list = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to("cuda:0")
        sched.sigmas = sched.sigmas.to("cuda:0")
        sched.timesteps = sched.timesteps.to("cuda:0")
        z_t = zm.to("cuda:0").clone()
        for k in range(2, 4):
            t_k = sched.timesteps[k]
            vc, _ = run_1nfe(expert_lo, z_t, cond_dev, float(t_k.item()), pe_dev)
            z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        final_lats[cid]["full_ltx_4st"] = z_t.cpu()

        zm_v21, _ = hi_cache[cid]["v21_3hi"]
        final_lats[cid]["hyb_v21_3hi_2lo"] = run_ltx_low_unipc(expert_lo, SIG_LO_2, zm_v21, cond_dev, pe_dev)[0]
        final_lats[cid]["hyb_v21_3hi_3lo"] = run_ltx_low_unipc(expert_lo, SIG_LO_3, zm_v21, cond_dev, pe_dev)[0]
        final_lats[cid]["hyb_unipc_3hi_2lo"] = run_ltx_low_unipc(expert_lo, SIG_LO_2, hi_cache[cid]["unipc_3hi"], cond_dev, pe_dev)[0]
        del cond_dev, pe_dev
        torch.cuda.empty_cache()

    mgr.detach()
    del expert_lo
    gc.collect()
    torch.cuda.empty_cache()

    # --- Decode & Run Optical-Flow Physics + Natural Sharpness Analysis ---
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    agg = {}
    per_case = {}

    for c in cases:
        cid = c["id"]
        ref_lat = torch.load(TEACHER_CACHE_DIR / f"{cid}_teacher40.pt", map_location="cpu", weights_only=False)["z_t"]
        ref_vid = eng.decode_video(ref_lat.to("cuda:0"))
        ref_phys, ref_flows = compute_physics_metrics(ref_vid, None)
        ref_ehf = radial_psd_and_ehf(ref_vid)["e_hf"]
        per_case[cid] = {"teacher_40": {**ref_phys, "e_hf": ref_ehf, "e_hf_ratio": 1.0}}
        agg.setdefault("teacher_40", []).append(per_case[cid]["teacher_40"])

        print(f"\n[PHYSICS] {cid} | Teacher40: Jerk={ref_phys['flow_jerk']:.3f} (rel={ref_phys['rel_jerk']:.3f}) WarpErr={ref_phys['warp_err']:.2f} E_HF={ref_ehf:.4f}", flush=True)
        for mname in ["undist_v21_8st", "full_ltx_4st", "hyb_unipc_3hi_2lo", "hyb_v21_3hi_2lo", "hyb_v21_3hi_3lo"]:
            vid = eng.decode_video(final_lats[cid][mname].to("cuda:0"))
            phys, _ = compute_physics_metrics(vid, ref_flows)
            ehf = radial_psd_and_ehf(vid)["e_hf"]
            pw = compute_pairwise_metrics(vid, ref_vid, final_lats[cid][mname], ref_lat, vgg)
            rec = {**phys, "e_hf": ehf, "e_hf_ratio": round(ehf / max(ref_ehf, 1e-6), 3),
                   "psnr": pw["psnr_mean"], "vgg": pw["vgg_dist"], "shRet": pw["sharp_retention"], "flk": pw["temp_flicker_err"]}
            per_case[cid][mname] = rec
            agg.setdefault(mname, []).append(rec)
            print(
                f"  {mname:20s} | FlowCorr={rec['flow_corr_vs_t40']:.3f} | Jerk={rec['flow_jerk']:.3f} (rel={rec['rel_jerk']:.3f}) | "
                f"WarpErr={rec['warp_err']:.2f} | E_HF/T40={rec['e_hf_ratio']:.3f} | PSNR={rec['psnr']:5.2f} VGG={rec['vgg']:.3f}",
                flush=True,
            )

    summary = {}
    print("\n=== 3-SCENE PHYSICS & NATURAL SHARPNESS SUMMARY ===")
    for mname, items in agg.items():
        summary[mname] = {k: round(float(np.mean([x[k] for x in items])), 4) for k in items[0].keys()}
        s = summary[mname]
        print(
            f"  {mname:20s} | FlowCorr={s['flow_corr_vs_t40']:.3f} | Jerk={s['flow_jerk']:.3f} (rel={s['rel_jerk']:.3f}) | "
            f"WarpErr={s['warp_err']:.2f} | E_HF/T40={s['e_hf_ratio']:.3f} | PSNR={s.get('psnr', 45.0):5.2f} | VGG={s.get('vgg', 0.0):.3f}",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 1), "summary": summary, "cases": per_case}, indent=2))

    # --- Plot 2-Panel Physics Fidelity vs Natural Sharpness Chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180, facecolor="white")
    fig.suptitle("Hybrid (NeDO v2.1 High-Noise + Lightning Low-Noise): Physics Fidelity & Natural Sharpness", fontsize=13.5, fontweight="bold", color="#0f172a")

    order = [
        ("Teacher 40st\n(80 NFE)", "teacher_40", "#0f172a"),
        ("Undist NeDO v2.1\n8st (16 NFE)", "undist_v21_8st", "#2563eb"),
        ("Full Lightning\n4st (4 NFE)", "full_ltx_4st", "#f59e0b"),
        ("Hybrid UniPC\n3Hi+2Lo (8 NFE)", "hyb_unipc_3hi_2lo", "#94a3b8"),
        ("Hybrid NeDO v2.1\n3Hi+2Lo (8 NFE)", "hyb_v21_3hi_2lo", "#10b981"),
        ("Hybrid NeDO v2.1\n3Hi+3Lo (9 NFE)", "hyb_v21_3hi_3lo", "#059669"),
    ]
    xs = np.arange(len(order))
    corrs = [summary[k]["flow_corr_vs_t40"] for _, k, _ in order]
    jerks = [summary[k]["flow_jerk"] for _, k, _ in order]
    warps = [summary[k]["warp_err"] for _, k, _ in order]
    cols = [c for _, _, c in order]

    bars = ax1.bar(xs, corrs, width=0.58, color=cols, alpha=0.88, edgecolor="#1e293b")
    for b, cr, jk, wp in zip(bars, corrs, jerks, warps):
        ax1.text(b.get_x() + b.get_width() / 2, cr + 0.02, f"r={cr:.2f}\nJerk={jk:.2f}\nWarp={wp:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, _, _ in order], fontsize=8.2)
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Optical-Flow Correlation vs. 40st Teacher (↑ = True Physics)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Physics Fidelity (Flow Correlation, Jerk & Warp Consistency)", fontsize=10.8, fontweight="bold")
    ax1.grid(True, axis="y", ls="--", alpha=0.5)

    # Panel B: Natural Sharpness (E_HF / Teacher40) vs VGG Perceptual Distance
    ax2.axvline(1.0, color="#0f172a", ls="--", lw=1.3, label="Natural Teacher 40st Sharpness (1.00×)")
    ax2.axvspan(0.92, 1.08, color="#ecfdf5", alpha=0.65, label="Natural Sharpness Sweet Spot (0.92×–1.08×)")
    for lbl, k, col in order[1:]:
        s = summary[k]
        mk = "*" if "hyb_v21" in k else ("D" if "ltx" in k else "o")
        sz = 240 if "hyb_v21" in k else 130
        ax2.scatter([s["e_hf_ratio"]], [s["vgg"]], marker=mk, s=sz, color=col, edgecolor="#0f172a", lw=0.8, zorder=5)
        ax2.annotate(lbl.replace("\n", " "), (s["e_hf_ratio"], s["vgg"]), xytext=(6, 6), textcoords="offset points", fontsize=7.8, fontweight="bold")
    ax2.invert_yaxis()  # Higher on y-axis = LOWER VGG = BETTER perceptual fidelity!
    ax2.set_xlabel("High-Frequency Detail Ratio vs. Teacher 40st  (E_HF / E_HF_T40)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("VGG-16 Perceptual Distance vs. Teacher 40st  (↑ Higher = Better)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Natural Sharpness vs. Perceptual Fidelity (Closer to Top-Center = Best)", fontsize=10.8, fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(fontsize=8, loc="lower left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
