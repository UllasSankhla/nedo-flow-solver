#!/usr/bin/env python3
"""Measure exact 1-step points (Undistilled 1st & Lightning 1st) on RTX 4080 (~20s) and render
the dedicated 2-panel Granularity vs. Travel Cost (NFEs & Curvature K) plot across 1, 2, 4, 8, 16, 40 steps.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_LIGHTNING_LORA_DIR,
    DEFAULT_NEG_PROMPT,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.build_granularity_curvature_frontier import radial_psd_and_ehf, run_1nfe
from scripts.validate_wan22_vertical_and_ood_4080 import (
    DAVIS_DIR,
    OUT_DIR,
    DynamicBlockOffloadManager,
    VGG16Perceptual,
    compute_pairwise_metrics,
    fit_image,
)
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, run_cfg

FRONTIER_JSON = OUT_DIR / "granularity_curvature_frontier.json"
TEACHER_CACHE_DIR = Path("/mnt/disk2/deflow/data/wan22_phaseA_teacher_cache")
OUT_PNG = OUT_DIR / "granularity_vs_travel_cost_1_to_40.png"


def main():
    t0 = time.perf_counter()
    data = json.loads(FRONTIER_JSON.read_text())

    cases = [
        dict(id="s1_labcoat_land_640x352_17f", seq="lab-coat", width=640, height=352, frames=17, seed=42,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_labcoat_vert_352x640_17f", seq="lab-coat", width=352, height=640, frames=17, seed=42,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_vert_352x640_17f", seq="parkour", width=352, height=640, frames=17, seed=43,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
    ]

    # Only High-Noise expert needed for 1-step (sigma=1.0 -> 0.0)! Takes ~20s total!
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
    expert = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    configure_expert_offload(expert, 5, mgr, "cuda:0")

    z_out_undist1, z_out_ltx1 = {}, {}
    # 1) Undistilled 1-step (CFG=3.5, 2 NFEs)
    for c in cases:
        cid = c["id"]
        vc, vu, _ = run_cfg(expert, z0_cache[cid].to("cuda:0"), cond_cache[cid].to("cuda:0"), 1000.0,
                            prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype),
                            prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype))
        v_cfg = vu + 3.5 * (vc - vu)
        z_out_undist1[cid] = (z0_cache[cid].to("cuda:0") - 1.0 * v_cfg).cpu()

    # 2) Attach BF16 High Lightning LoRA -> 1-step (CFG=1.0, 1 NFE)
    mgr.detach()
    attach_lora_to_fp8_expert(expert, os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"), strength=1.0)
    configure_expert_offload(expert, 5, mgr, "cuda:0")
    for c in cases:
        cid = c["id"]
        vc = run_1nfe(expert, z0_cache[cid].to("cuda:0"), cond_cache[cid].to("cuda:0"), 1000.0,
                      prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype))
        z_out_ltx1[cid] = (z0_cache[cid].to("cuda:0") - 1.0 * vc).cpu()

    mgr.detach()
    del expert
    gc.collect()
    torch.cuda.empty_cache()

    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    for key, z_dict, nfe in [("undist_euler_1st", z_out_undist1, 2), ("ltx_euler_1st", z_out_ltx1, 1)]:
        items = []
        for c in cases:
            cid = c["id"]
            ref_lat = torch.load(TEACHER_CACHE_DIR / f"{cid}_teacher40.pt", map_location="cpu", weights_only=False)["z_t"]
            ref_vid = eng.decode_video(ref_lat.to("cuda:0"))
            vid = eng.decode_video(z_dict[cid].to("cuda:0"))
            psd = radial_psd_and_ehf(vid)
            pw = compute_pairwise_metrics(vid, ref_vid, z_dict[cid], ref_lat, vgg)
            items.append({"e_hf": psd["e_hf"], "f90": psd["f90"], "sharp_retention": pw["sharp_retention"], "psnr": pw["psnr_mean"], "vgg": pw["vgg_dist"], "psd": psd["psd"]})
        data["frontier_methods"][key] = {
            "nfe": nfe,
            "e_hf_mean": round(float(np.mean([x["e_hf"] for x in items])), 5),
            "f90_mean": round(float(np.mean([x["f90"] for x in items])), 4),
            "sharp_retention_mean": round(float(np.mean([x["sharp_retention"] for x in items])), 3),
            "psnr_vs_t40": round(float(np.mean([x["psnr"] for x in items])), 2),
            "vgg_vs_t40": round(float(np.mean([x["vgg"] for x in items])), 4),
            "psd_mean": [float(v) for v in np.mean([x["psd"] for x in items], axis=0)],
        }
        sm = data["frontier_methods"][key]
        print(f"[1-STEP] {key:18s} | NFE={nfe} | E_HF={sm['e_hf_mean']:.4f} | shRet={sm['sharp_retention_mean']:.3f} | PSNR={sm['psnr_vs_t40']:.2f} | VGG={sm['vgg_vs_t40']:.3f}", flush=True)

    FRONTIER_JSON.write_text(json.dumps(data, indent=2))

    # =================== PLOT DEDICATED 2-PANEL 1..40 STEP FRONTIER ===================
    sm = data["frontier_methods"]
    vae_ehf = data["vae_ceiling"]["e_hf_mean"]
    real_ehf = data["real_video"]["e_hf_mean"]
    curv = data["curvature_backbones"]
    norm_g = lambda ehf: 100.0 * ehf / vae_ehf

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180, facecolor="white")
    fig.suptitle(
        "Granularity Achieved vs. Travel Cost (NFEs & Curvature K) Across 1, 2, 4, 8, 16, 40 Steps",
        fontsize=14, fontweight="bold", color="#0f172a", y=0.98,
    )

    # --- Left Panel: Granularity vs NFEs across exact 1, 2, 4, 8, 16, 40 steps ---
    ax1.axhline(100.0, color="#0f172a", ls="--", lw=1.5, label=f"3D VAE Granularity Ceiling (E_HF={vae_ehf:.4f} = 100%)")
    ax1.axhline(norm_g(real_ehf), color="#94a3b8", ls=":", lw=1.2, label=f"Real DAVIS Video (E_HF={real_ehf:.4f})")

    # Undistilled Wan2.2 (1, 2, 4, 8, 16, 40 steps -> 2, 4, 8, 16, 32, 80 NFEs)
    u_pts = [
        ("1st", "undist_euler_1st"),
        ("2st", "undist_euler_2st"),
        ("4st", "undist_euler_4st"),
        ("8st", "undist_euler_8st"),
        ("16st", "undist_euler_16st"),
        ("40st", "teacher_40"),
    ]
    ux = [sm[k]["nfe"] for _, k in u_pts]
    uy = [norm_g(sm[k]["e_hf_mean"]) for _, k in u_pts]
    ax1.plot(ux, uy, "o-", color="#ef4444", lw=2.4, ms=7, label="Wan2.2-A14B Undistilled (Euler, CFG=3.5, 2 NFE/step)")
    for (lbl, k), x, y in zip(u_pts, ux, uy):
        dy = -5.0 if lbl in ("4st", "2st") else 3.2
        ax1.annotate(f"{lbl}\n({x} NFE)", (x, y), xytext=(0, dy * 2.5), textcoords="offset points",
                     ha="center", fontsize=7.6, color="#b91c1c", fontweight="bold")

    # Undistilled UniPC (4, 8, 16, 40)
    uu_pts = ["undist_unipc_4st", "undist_unipc_8st", "undist_unipc_16st", "teacher_40"]
    ax1.plot([sm[k]["nfe"] for k in uu_pts], [norm_g(sm[k]["e_hf_mean"]) for k in uu_pts],
             "s--", color="#f97316", lw=1.8, ms=5.5, label="Wan2.2-A14B Undistilled (UniPC, CFG=3.5)")

    # NeDO v2.1 8st (16 NFEs)
    nx, ny = sm["undist_nedo_v21_8st"]["nfe"], norm_g(sm["undist_nedo_v21_8st"]["e_hf_mean"])
    ax1.scatter([nx], [ny], marker="*", s=280, color="#2563eb", edgecolor="#0f172a", lw=0.9, zorder=7,
                label=f"Wan2.2 + NeDO v2.1 (8st / 16 NFE, PSNR 24.0 dB)")
    ax1.annotate("NeDO v2.1 8st\n(best VGG 0.59)", (nx, ny), xytext=(12, -26), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.1), fontsize=8, color="#1d4ed8", fontweight="bold")

    # Lightning LoRA (1, 2, 4, 8, 16 steps -> 1, 2, 4, 8, 16 NFEs)
    l_pts = [
        ("1st", "ltx_euler_1st"),
        ("2st", "ltx_euler_2st"),
        ("4st", "ltx_euler_4st"),
        ("8st", "ltx_euler_8st"),
        ("16st", "ltx_euler_16st"),
    ]
    lx = [sm[k]["nfe"] for _, k in l_pts]
    ly = [norm_g(sm[k]["e_hf_mean"]) for _, k in l_pts]
    ax1.plot(lx, ly, "D-", color="#10b981", lw=2.5, ms=7, label="Wan2.2 + Lightning LoRA (Euler, CFG=1.0, 1 NFE/step)")
    for (lbl, k), x, y in zip(l_pts, lx, ly):
        dy = 3.6 if lbl != "4st" else -5.2
        ax1.annotate(f"{lbl}", (x, y), xytext=(0, dy * 2.5), textcoords="offset points",
                     ha="center", fontsize=8, color="#047857", fontweight="bold")

    # Lightning UniPC 4st star
    ax1.scatter([4], [norm_g(sm["ltx_unipc_4st"]["e_hf_mean"])], marker="^", s=110, color="#047857", zorder=6,
                label="Lightning UniPC 4st (4 NFE = 94.4% VAE Ceiling)")

    ax1.set_xscale("log")
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 80])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(0.85, 105)
    ax1.set_ylim(min(min(uy), min(ly)) - 12, 126)
    ax1.set_xlabel("Travel Cost — Total DiT NFEs (log scale; steps = 1, 2, 4, 8, 16, 40)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Granularity Achieved (% of 3D VAE HF Energy Ceiling)", fontsize=10, fontweight="bold")
    ax1.set_title("Left: Granularity vs. NFE Travel Cost (1, 2, 4, 8, 16, 40 Steps)", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.grid(True, which="both", alpha=0.6)
    ax1.legend(fontsize=7.6, loc="lower right", framealpha=0.94)

    # --- Right Panel: Granularity vs. Measured Curvature K & Detail-per-Turn Efficiency eta ---
    # Compare exact models on (Curvature K_total, Granularity % of ceiling) + efficiency contours!
    ax2.axhline(100.0, color="#0f172a", ls="--", lw=1.3, alpha=0.7, label="3D VAE Ceiling (100%)")
    pts_k = [
        ("Lightning LoRA\n4st (K=0.47, η=201)", curv["ltx_4st"]["k_total_mean"], norm_g(sm["ltx_unipc_4st"]["e_hf_mean"]), "#059669", "D", 140),
        ("Lightning LoRA\n8st (K=0.88, η=108)", curv["ltx_8st"]["k_total_mean"], norm_g(sm["ltx_unipc_8st"]["e_hf_mean"]), "#10b981", "D", 140),
        ("Lightning LoRA\n16st (K=1.57, η=64)", curv["ltx_16st"]["k_total_mean"], norm_g(sm["ltx_euler_16st"]["e_hf_mean"]), "#34d399", "D", 120),
        ("MiniMax-H3 33B\n(K=2.68, 30st ref)", curv["minimax_h3_33b"]["k_total_mean"], 91.5, "#2563eb", "s", 140),
        ("Wan2.2-A14B Undist\n40st Teacher (K=6.80, η=13)", curv["wan22_a14b_land"]["k_total_mean"], norm_g(sm["teacher_40"]["e_hf_mean"]), "#ef4444", "o", 150),
        ("Wan2.2-A14B + NeDO v2.1\n8st (K=6.80 field, 16 NFE)", curv["wan22_a14b_land"]["k_total_mean"], norm_g(sm["undist_nedo_v21_8st"]["e_hf_mean"]), "#1d4ed8", "*", 260),
    ]
    # Shade ideal top-left region (High Granularity, Low Curvature)
    ax2.axvspan(0.0, 2.0, ymin=0.62, ymax=1.0, color="#ecfdf5", alpha=0.65, zorder=0)
    ax2.text(1.0, 108.5, "IDEAL ZONE\nHigh Granularity\nLow Curvature K", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color="#047857", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#10b981", alpha=0.9))

    for lbl, kx, gy, col, mk, sz in pts_k:
        ax2.scatter([kx], [gy], marker=mk, s=sz, color=col, edgecolor="#0f172a", lw=0.8, zorder=5)
        ox, oy = (8, 8)
        if "4st" in lbl:
            ox, oy = (10, -24)
        elif "8st (K=0.88" in lbl:
            ox, oy = (10, -4)
        elif "16st" in lbl:
            ox, oy = (8, 8)
        elif "MiniMax" in lbl:
            ox, oy = (10, -10)
        elif "Teacher" in lbl:
            ox, oy = (-118, 12)
        elif "NeDO v2.1" in lbl:
            ox, oy = (-132, -26)
        ax2.annotate(lbl, (kx, gy), xytext=(ox, oy), textcoords="offset points",
                     fontsize=7.8, fontweight="bold", color="#0f172a",
                     arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8))

    # Draw arrow showing distillation shift (Wan2.2 Undist -> Lightning LoRA: 14.5x lower K!)
    ax2.annotate(
        "", xy=(0.55, norm_g(sm["ltx_unipc_4st"]["e_hf_mean"])),
        xytext=(6.65, norm_g(sm["teacher_40"]["e_hf_mean"])),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=2.0, ls="--", connectionstyle="arc3,rad=-0.16"),
    )
    ax2.text(3.7, 97.5, "Lightning LoRA Distillation:\nK cut 14.5× (6.80 → 0.47)\nwhile preserving >94% Granularity!",
             ha="center", fontsize=8.0, fontweight="bold", color="#047857",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#6ee7b7", alpha=0.92))

    ax2.set_xlim(0, 7.6)
    ax2.set_ylim(74, 114)
    ax2.set_xlabel("Global Curvature Budget  K_total = Σ‖Δv_k‖ / ‖z₁−z₀‖  (Lower = Straighter)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Granularity Achieved (% of 3D VAE Ceiling)", fontsize=10, fontweight="bold")
    ax2.set_title("Right: Granularity vs. Curvature Budget K (Detail-per-Turn η = G / K)", fontsize=11, fontweight="bold", color="#0f172a")
    ax2.grid(True, alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
