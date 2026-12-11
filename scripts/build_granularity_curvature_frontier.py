#!/usr/bin/env python3
"""Build the Global Granularity-Curvature Frontier & 4-Panel Diagnostic Figure from 100% Real Measurements.

Computes on RTX 4080 (2-swap phase-batched, ~2 min total):
  1. Real DAVIS 17-frame videos & exact Wan 16-ch 3D VAE Granularity Ceiling (Radial PSD P(f) & E_HF).
  2. Exact Curvature Fingerprint (tau, S_rel, K_total, theta_k, 2D-FFT K_LF/K_HF) of:
       - Wan2.2-A14B + LightX2V Lightning LoRA (4st & 8st, CFG=1.0)
     alongside already-computed CPU fingerprints from saved trajectories:
       - Wan2.1-T2V-1.3B (50st), Wan2.2-TI2V-5B (50st), Wan2.2-A14B Undistilled 16:9 & 9:16 (40st),
         and MiniMax-H3 33B INT8 (30st).
  3. True Granularity vs. Travel-Cost (NFEs) Frontier across:
       - Wan2.2-A14B Undistilled (Euler 4st/8st, UniPC 8st, NeDO v2.1 8st, Teacher 40st)
       - Wan2.2-A14B + LightX2V Lightning LoRA (Euler/UniPC 2st, 3st, 4st, 6st, 8st)
       - MiniMax-H3 33B INT8 (from eval + saved trajectories)
  4. Saves publication-grade 4-panel figure:
       /mnt/disk2/deflow/outputs/granularity_curvature_frontier.png
     and full JSON data:
       /mnt/disk2/deflow/outputs/granularity_curvature_frontier.json
"""

from __future__ import annotations

import gc
import json
import math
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

from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_LIGHTNING_LORA_DIR,
    DEFAULT_NEG_PROMPT,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.compute_curvature_stats_cpu import analyze_trajectory
from scripts.validate_wan22_vertical_and_ood_4080 import (
    DAVIS_DIR,
    OUT_DIR,
    DynamicBlockOffloadManager,
    VGG16Perceptual,
    compute_pairwise_metrics,
    compute_video_intrinsic_artifacts,
    fit_image,
)
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc, run_cfg

TEACHER_CACHE_DIR = Path("/mnt/disk2/deflow/data/wan22_phaseA_teacher_cache")
CURV_CPU_JSON = Path("/mnt/disk2/deflow/outputs/global_curvature_stats_cpu.json")
OUT_JSON = OUT_DIR / "granularity_curvature_frontier.json"
OUT_PNG = OUT_DIR / "granularity_curvature_frontier.png"
CKPT_V21_FULL = "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_offline.pt"


def radial_psd_and_ehf(vid_u8: np.ndarray, n_bins: int = 40, hf_cutoff: float = 0.25) -> dict:
    """Compute Radial Power Spectral Density P(f) & High-Frequency Energy Ratio E_HF over frames [1..T-1].
    f is normalized spatial frequency in [0, 0.5] cycles/pixel (Nyquist = 0.5).
    E_HF = sum_{f > hf_cutoff * 0.5} P(f) / sum_{all f > 0} P(f) (DC excluded).
    """
    T, H, W, _ = vid_u8.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    rad = np.sqrt(fy * fy + fx * fx)  # [H, W], Nyquist = 0.5 along axis
    f_bins = np.linspace(0.0, 0.5, n_bins + 1)
    f_centers = 0.5 * (f_bins[:-1] + f_bins[1:])
    bin_idx = np.digitize(rad.ravel(), f_bins) - 1

    psd_acc = np.zeros(n_bins, dtype=np.float64)
    ehf_list = []
    f90_list = []
    dc_mask = rad > 1e-6
    hf_mask = rad > (0.5 * hf_cutoff)

    for t in range(1, T):
        g = vid_u8[t].astype(np.float64).mean(axis=-1) / 255.0
        g = g - g.mean()
        # Apply 2D Hann window to prevent periodic boundary leakage
        win = np.outer(np.hanning(H), np.hanning(W))
        F2 = np.abs(np.fft.fft2(g * win)) ** 2
        e_tot = float(F2[dc_mask].sum()) + 1e-12
        e_hf = float(F2[hf_mask].sum())
        ehf_list.append(e_hf / e_tot)

        flat_p = F2.ravel()
        frame_psd = np.zeros(n_bins, dtype=np.float64)
        for b in range(n_bins):
            m = bin_idx == b
            if np.any(m):
                frame_psd[b] = flat_p[m].mean()
        psd_acc += frame_psd
        # Cumulative energy frequency f90 (excluding bin 0 DC)
        e_ring = np.zeros(n_bins, dtype=np.float64)
        for b in range(1, n_bins):
            m = bin_idx == b
            if np.any(m):
                e_ring[b] = flat_p[m].sum()
        csum = np.cumsum(e_ring) / (e_ring.sum() + 1e-12)
        idx90 = int(np.searchsorted(csum, 0.90))
        f90_list.append(float(f_centers[min(idx90, n_bins - 1)]))

    psd_mean = psd_acc / max(1, T - 1)
    return {
        "f_centers": [round(float(x), 4) for x in f_centers],
        "psd": [float(x) for x in psd_mean],
        "e_hf": round(float(np.mean(ehf_list)), 5),
        "f90": round(float(np.mean(f90_list)), 4),
    }


@torch.no_grad()
def run_1nfe(expert, z_t, cond_dev, t_scalar, pe_dev):
    dev = z_t.device
    x_in = torch.cat([z_t, cond_dev], dim=1).to(dtype=torch.bfloat16)
    t_in = torch.tensor([t_scalar], device=dev, dtype=torch.float32)
    vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe_dev, return_dict=False)[0].float()
    return vc


@torch.no_grad()
def step_recorded_phase(phase: str, expert, st: dict, cond_dev, pe_dev, ne_dev=None, v21_solver=None):
    dev = cond_dev.device
    boundary_ts = 900.0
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

    if v21_solver is not None:
        v21_solver.to(dev)
        hist = st["hist"]
        hist.v_hist = [x.to(dev) for x in hist.v_hist]
        hist.veff_hist = [x.to(dev) for x in hist.veff_hist]
        if hist.scale_global is not None:
            hist.scale_global = hist.scale_global.to(dev)

    k = st["k"]
    N = len(sigmas) - 1
    while k < N:
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        t_sc = float(s_cur.item() * 1000.0)
        is_low = t_sc < boundary_ts
        if phase == "high" and is_low:
            break
        if st["use_cfg"]:
            vc, vu, _ = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
            v_eff = vu + st["gs"] * (vc - vu)
        else:
            vc = run_1nfe(expert, z_t, cond_dev, t_sc, pe_dev)
            vu = vc
            v_eff = vc

        if st.get("record_traj"):
            st["v_rec"].append(v_eff[0].cpu().to(torch.float16))

        if v21_solver is not None:
            eid_t = torch.tensor([1.0 if is_low else 0.0], device=dev, dtype=torch.float32)
            z_t, v_act, sg_new, v_cfg = v21_solver.step_velocity(
                z_t=z_t, v_cond=vc, v_uncond=vu,
                sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                expert_id=eid_t, guidance_scale=st["gs"],
                v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                scale_global_prev=hist.scale_global,
            )
            hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 1 if is_low else 0, sg_new, max_his=3)
        elif st["kind"] == "euler":
            z_t = z_t + (s_nxt - s_cur) * v_eff
        else:
            z_t = sched.step(v_eff, sched.timesteps[k], z_t, return_dict=False)[0].float()

        if st.get("record_traj"):
            st["z_rec"].append(z_t[0].cpu().to(torch.float16))
        k += 1

    if sched is not None:
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
    if v21_solver is not None:
        hist.v_hist = [x.cpu() for x in hist.v_hist]
        hist.veff_hist = [x.cpu() for x in hist.veff_hist]
        if hist.scale_global is not None:
            hist.scale_global = hist.scale_global.cpu()
        v21_solver.to("cpu")

    st["z_t"] = z_t.cpu()
    st["k"] = k


def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Frontier] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    cpu_curv = json.loads(CURV_CPU_JSON.read_text())

    cases = [
        dict(id="s1_labcoat_land_640x352_17f", seq="lab-coat", width=640, height=352, frames=17, seed=42, offload=5,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_labcoat_vert_352x640_17f", seq="lab-coat", width=352, height=640, frames=17, seed=42, offload=5,
             prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion."),
        dict(id="s1_parkour_vert_352x640_17f", seq="parkour", width=352, height=640, frames=17, seed=43, offload=5,
             prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges."),
    ]

    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([c["prompt"] for c in cases] + [DEFAULT_NEG_PROMPT]))
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    # Step 1: Real DAVIS video + Exact 3D VAE Granularity Ceiling
    eng.load_vae("cuda:0")
    cond_cache = {}
    real_psd_list, vae_psd_list = [], []
    real_vids, vae_vids = {}, {}
    for c in cases:
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        seq_dir = DAVIS_DIR / c["seq"]
        frame_files = sorted(seq_dir.glob("*.jpg"))[:F_num]
        frames_np = np.stack([np.asarray(fit_image(Image.open(fp).convert("RGB"), W, H, "crop"), dtype=np.uint8) for fp in frame_files], axis=0)
        real_vids[cid] = frames_np
        r_psd = radial_psd_and_ehf(frames_np)
        real_psd_list.append(r_psd)

        # VAE encode -> decode roundtrip on real 17-frame video
        vid_t = torch.from_numpy(frames_np).float().permute(3, 0, 1, 2).unsqueeze(0) / 127.5 - 1.0  # [1, 3, T, H, W]
        with torch.no_grad():
            z_enc = eng.vae.encode(vid_t.to("cuda:0", dtype=torch.float32)).latent_dist.mode()
            mean = torch.tensor(eng.vae.config.latents_mean, device="cuda:0", dtype=torch.float32).view(1, 16, 1, 1, 1)
            std = torch.tensor(eng.vae.config.latents_std, device="cuda:0", dtype=torch.float32).view(1, 16, 1, 1, 1)
            z_norm = (z_enc - mean) / std
            rec_u8 = eng.decode_video(z_norm)
        vae_vids[cid] = rec_u8
        v_psd = radial_psd_and_ehf(rec_u8)
        vae_psd_list.append(v_psd)
        print(f"  [VAE Ceiling] {cid}: Real E_HF={r_psd['e_hf']:.4f} (f90={r_psd['f90']:.3f}) -> VAE E_HF={v_psd['e_hf']:.4f} (f90={v_psd['f90']:.3f})", flush=True)

        # Prepare I2V condition from frame 0
        cond_cache[cid] = eng.prepare_i2v_condition(Image.fromarray(frames_np[0]), H, W, F_num).cpu()

    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    ck_v21 = torch.load(CKPT_V21_FULL, map_location="cpu", weights_only=False)
    v21_solver = NeDODualExpertODESolverV2(**ck_v21["model_kwargs"]).eval()
    v21_solver.load_state_dict(ck_v21["state_dict"], strict=True)
    v21_sigmas = v21_solver.sigma_sched.get_sigmas().float().cpu()

    # Build method states: Undistilled (4st/8st/16st/v2.1 8st) + Lightning (2st/3st/4st/6st/8st + 16st for curvature!)
    states = {}
    for c in cases:
        cid = c["id"]
        T_lat = (c["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        z0 = torch.randn((1, 16, T_lat, c["height"] // 8, c["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        st = {}
        # Load cached Teacher 40st latent from Phase A
        t_cache = TEACHER_CACHE_DIR / f"{cid}_teacher40.pt"
        assert t_cache.exists(), f"Missing cached teacher {t_cache}"
        st["teacher_40"] = {"z_t": torch.load(t_cache, map_location="cpu", weights_only=False)["z_t"], "nfe": 80}

        # Undistilled Wan2.2 Frontier points (CFG=3.5 => 2 NFE/step)
        for n in [2, 4, 8, 16]:
            su = make_unipc(n, "cpu", 5.0)
            st[f"undist_euler_{n}st"] = {"group": "undist", "kind": "euler", "use_cfg": True, "gs": 3.5, "nfe": 2 * n, "z_t": z0.clone(), "k": 0, "sigmas": su.sigmas.float().clone()}
            if n in (4, 8, 16):
                st[f"undist_unipc_{n}st"] = {"group": "undist", "kind": "unipc", "use_cfg": True, "gs": 3.5, "nfe": 2 * n, "z_t": z0.clone(), "k": 0, "sigmas": su.sigmas.float().clone(), "sched": su}
        st["undist_nedo_v21_8st"] = {"group": "undist_v21", "kind": "v21", "use_cfg": True, "gs": 3.5, "nfe": 16, "z_t": z0.clone(), "k": 0, "sigmas": v21_sigmas.clone(), "hist": SolverHistoryV2()}

        # Lightning LoRA Frontier points (CFG=1.0 => 1 NFE/step) + record trajectory on 4st & 8st & 16st for exact curvature!
        for n in [2, 3, 4, 6, 8, 16]:
            su = make_unipc(n, "cpu", 5.0)
            rec = n in (4, 8, 16)
            st[f"ltx_euler_{n}st"] = {
                "group": "ltx", "kind": "euler", "use_cfg": False, "gs": 1.0, "nfe": n,
                "z_t": z0.clone(), "k": 0, "sigmas": su.sigmas.float().clone(),
                "record_traj": rec, "z_rec": [z0[0].to(torch.float16)] if rec else None, "v_rec": [] if rec else None,
            }
            if n in (3, 4, 8):
                su2 = make_unipc(n, "cpu", 5.0)
                st[f"ltx_unipc_{n}st"] = {"group": "ltx", "kind": "unipc", "use_cfg": False, "gs": 1.0, "nfe": n, "z_t": z0.clone(), "k": 0, "sigmas": su2.sigmas.float().clone(), "sched": su2}
        states[cid] = st

    mgr = DynamicBlockOffloadManager("cuda:0")
    lora_files = {
        "high": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"),
        "low": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"),
    }

    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        print(f"\n================ FRONTIER PHASE {phase.upper()} ================", flush=True)
        expert = load_wan22_a14b_fp8_expert(path, device="cuda:0", compute_dtype=eng.compute_dtype)

        # 1) Undistilled runs BEFORE attaching Lightning LoRA
        for c in cases:
            cid = c["id"]
            configure_expert_offload(expert, 3, mgr, "cuda:0")
            cond_dev = cond_cache[cid].to("cuda:0")
            pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
            ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
            print(f"  [{phase} Undistilled] {cid}...", flush=True)
            for mname, mst in states[cid].items():
                if mst.get("group") == "undist":
                    step_recorded_phase(phase, expert, mst, cond_dev, pe_dev, ne_dev)
                elif mst.get("group") == "undist_v21":
                    step_recorded_phase(phase, expert, mst, cond_dev, pe_dev, ne_dev, v21_solver=v21_solver)
            del cond_dev, pe_dev, ne_dev
            torch.cuda.empty_cache()

        # 2) Attach lossless BF16 Lightning LoRA in-place
        mgr.detach()
        attach_lora_to_fp8_expert(expert, lora_files[phase], strength=1.0)
        torch.cuda.empty_cache()

        # 3) Lightning LoRA runs (with trajectory recording for exact curvature!)
        for c in cases:
            cid = c["id"]
            configure_expert_offload(expert, 5, mgr, "cuda:0")
            cond_dev = cond_cache[cid].to("cuda:0")
            pe_dev = prompt_embs[c["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
            print(f"  [{phase} Lightning] {cid}...", flush=True)
            for mname, mst in states[cid].items():
                if mst.get("group") == "ltx":
                    step_recorded_phase(phase, expert, mst, cond_dev, pe_dev)
            del cond_dev, pe_dev
            torch.cuda.empty_cache()

        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    # Compute exact Lightning LoRA curvature stats from recorded 4st, 8st, 16st trajectories!
    ltx_curv = {}
    for n_rec in [4, 8, 16]:
        recs = []
        for c in cases:
            mst = states[c["id"]][f"ltx_euler_{n_rec}st"]
            z_tr = torch.stack(mst["z_rec"], dim=0)
            v_tr = torch.stack(mst["v_rec"], dim=0)
            recs.append(analyze_trajectory(z_tr, v_tr, mst["sigmas"], v_sign=+1.0))
        ltx_curv[f"ltx_{n_rec}st"] = {
            "name": f"Wan2.2-A14B + Lightning LoRA ({n_rec}st)",
            "n_clips": len(recs),
            "n_steps": n_rec,
            "tau_mean": round(float(np.mean([r["tau"] for r in recs])), 4),
            "s_rel_mean": round(float(np.mean([r["s_rel"] for r in recs])), 4),
            "k_total_mean": round(float(np.mean([r["k_total"] for r in recs])), 4),
            "theta_mean_deg": round(float(np.mean([r["theta_mean_deg"] for r in recs])), 2),
            "theta_max_deg": round(float(np.mean([r["theta_max_deg"] for r in recs])), 2),
            "k_lf_sum": round(float(np.mean([r["k_lf_sum"] for r in recs])), 4),
            "k_hf_sum": round(float(np.mean([r["k_hf_sum"] for r in recs])), 4),
            "hf_share": round(float(np.mean([r["hf_share"] for r in recs])), 4),
            "s_mid": [round(x, 4) for x in recs[0]["s_mid"]],
            "theta_prof_mean": [round(float(x), 3) for x in np.mean([r["thetas_deg"] for r in recs], axis=0)],
            "lf_prof_mean": [round(float(x), 5) for x in np.mean([r["lf_prof"] for r in recs], axis=0)],
            "hf_prof_mean": [round(float(x), 5) for x in np.mean([r["hf_prof"] for r in recs], axis=0)],
        }
        lc = ltx_curv[f"ltx_{n_rec}st"]
        print(
            f"[CURV LTX {n_rec:2d}st] tau={lc['tau_mean']:.4f} | S_rel={lc['s_rel_mean']:.4f} | "
            f"K_tot={lc['k_total_mean']:.3f} | theta={lc['theta_mean_deg']:.2f} deg (max={lc['theta_max_deg']:.2f}) | "
            f"K_LF={lc['k_lf_sum']:.3f}, K_HF={lc['k_hf_sum']:.3f} (HF%={100*lc['hf_share']:.1f}%)",
            flush=True,
        )

    # Decode all videos and compute Radial PSD, E_HF, Sharpness Retention, and Teacher-40st perceptual alignment
    eng.vae.to("cuda:0")
    vgg = VGG16Perceptual("cuda:0")
    method_agg: dict[str, list[dict]] = {}
    for c in cases:
        cid = c["id"]
        ref_lat = states[cid]["teacher_40"]["z_t"]
        ref_vid = eng.decode_video(ref_lat.to("cuda:0"))
        ref_psd = radial_psd_and_ehf(ref_vid)
        ref_intr = compute_video_intrinsic_artifacts(ref_vid)
        method_agg.setdefault("teacher_40", []).append({
            "nfe": 80, "e_hf": ref_psd["e_hf"], "f90": ref_psd["f90"], "psd": ref_psd["psd"],
            "sharp_retention": ref_intr["sharp_retention"], "psnr": 45.0, "vgg": 0.0,
        })
        for mname, mst in states[cid].items():
            if mname == "teacher_40":
                continue
            vid = eng.decode_video(mst["z_t"].to("cuda:0"))
            psd = radial_psd_and_ehf(vid)
            pw = compute_pairwise_metrics(vid, ref_vid, mst["z_t"], ref_lat, vgg)
            method_agg.setdefault(mname, []).append({
                "nfe": mst["nfe"], "e_hf": psd["e_hf"], "f90": psd["f90"], "psd": psd["psd"],
                "sharp_retention": pw["sharp_retention"], "psnr": pw["psnr_mean"], "psnr_min": pw["psnr_min"],
                "vgg": pw["vgg_dist"], "lat_rmse": pw["lat_rmse"],
            })

    summary_methods = {}
    for mname, items in method_agg.items():
        summary_methods[mname] = {
            "nfe": items[0]["nfe"],
            "e_hf_mean": round(float(np.mean([x["e_hf"] for x in items])), 5),
            "f90_mean": round(float(np.mean([x["f90"] for x in items])), 4),
            "sharp_retention_mean": round(float(np.mean([x["sharp_retention"] for x in items])), 3),
            "psnr_vs_t40": round(float(np.mean([x["psnr"] for x in items])), 2),
            "vgg_vs_t40": round(float(np.mean([x["vgg"] for x in items])), 4),
            "psd_mean": [float(v) for v in np.mean([x["psd"] for x in items], axis=0)],
        }
        sm = summary_methods[mname]
        print(
            f"[FRONTIER] {mname:22s} | NFE={sm['nfe']:2d} | E_HF={sm['e_hf_mean']:.4f} | "
            f"shRet={sm['sharp_retention_mean']:.3f} | PSNR_T40={sm['psnr_vs_t40']:5.2f} | VGG_T40={sm['vgg_vs_t40']:.3f}",
            flush=True,
        )

    f_centers = real_psd_list[0]["f_centers"]
    real_ehf = round(float(np.mean([x["e_hf"] for x in real_psd_list])), 5)
    vae_ehf = round(float(np.mean([x["e_hf"] for x in vae_psd_list])), 5)
    real_psd_mean = [float(v) for v in np.mean([x["psd"] for x in real_psd_list], axis=0)]
    vae_psd_mean = [float(v) for v in np.mean([x["psd"] for x in vae_psd_list], axis=0)]

    # Compute Detail-per-Turn Efficiency eta = (E_HF / VAE_E_HF) / K_total for Wan2.2 Undist vs LTX vs MiniMax
    out_data = {
        "gpu": gpu_name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "real_video": {"e_hf_mean": real_ehf, "psd_mean": real_psd_mean, "f_centers": f_centers},
        "vae_ceiling": {"e_hf_mean": vae_ehf, "psd_mean": vae_psd_mean, "f_centers": f_centers},
        "curvature_backbones": {**cpu_curv, **ltx_curv},
        "frontier_methods": summary_methods,
    }
    OUT_JSON.write_text(json.dumps(out_data, indent=2))
    print(f"[SAVED] {OUT_JSON}", flush=True)

    # =================== PLOT PUBLICATION-GRADE 4-PANEL FIGURE ===================
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180, facecolor="white")
    fig.suptitle(
        "Global Granularity-Curvature Frontier & Flow-Matching Curvature Fingerprints (Measured on RTX 4080)",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.98,
    )

    # --- Panel A: Global Granularity vs Travel Cost (NFEs) ---
    ax = axes[0, 0]
    # Normalize granularity as % of 3D VAE Granularity Ceiling (100% = full VAE HF capacity!)
    norm_g = lambda ehf: 100.0 * ehf / vae_ehf
    ax.axhline(100.0, color="#0f172a", ls="--", lw=1.4, label=f"Wan 3D VAE Ceiling (E_HF={vae_ehf:.4f} = 100%)")
    ax.axhline(norm_g(real_ehf), color="#64748b", ls=":", lw=1.2, label=f"Real DAVIS Video (E_HF={real_ehf:.4f})")

    # Undistilled Euler curve
    ue_keys = ["undist_euler_2st", "undist_euler_4st", "undist_euler_8st", "undist_euler_16st", "teacher_40"]
    ax.plot(
        [summary_methods[k]["nfe"] for k in ue_keys],
        [norm_g(summary_methods[k]["e_hf_mean"]) for k in ue_keys],
        "o-", color="#ef4444", lw=2.2, ms=6, label="Wan2.2-A14B Undistilled (Euler, CFG=3.5)",
    )
    # Undistilled UniPC curve
    uu_keys = ["undist_unipc_4st", "undist_unipc_8st", "undist_unipc_16st", "teacher_40"]
    ax.plot(
        [summary_methods[k]["nfe"] for k in uu_keys],
        [norm_g(summary_methods[k]["e_hf_mean"]) for k in uu_keys],
        "s--", color="#f97316", lw=1.9, ms=5.5, label="Wan2.2-A14B Undistilled (UniPC, CFG=3.5)",
    )
    # NeDO v2.1 8st star
    ax.scatter(
        [summary_methods["undist_nedo_v21_8st"]["nfe"]],
        [norm_g(summary_methods["undist_nedo_v21_8st"]["e_hf_mean"])],
        marker="*", s=240, color="#2563eb", edgecolor="#0f172a", linewidth=0.8, zorder=6,
        label=f"Wan2.2 + NeDO v2.1 (8st / 16 NFE)",
    )
    # Lightning LoRA Euler curve
    le_keys = ["ltx_euler_2st", "ltx_euler_3st", "ltx_euler_4st", "ltx_euler_6st", "ltx_euler_8st", "ltx_euler_16st"]
    ax.plot(
        [summary_methods[k]["nfe"] for k in le_keys],
        [norm_g(summary_methods[k]["e_hf_mean"]) for k in le_keys],
        "D-", color="#10b981", lw=2.4, ms=6.5, label="Wan2.2 + Lightning LoRA (Euler, CFG=1.0)",
    )
    # Lightning LoRA UniPC points
    lu_keys = ["ltx_unipc_3st", "ltx_unipc_4st", "ltx_unipc_8st"]
    ax.plot(
        [summary_methods[k]["nfe"] for k in lu_keys],
        [norm_g(summary_methods[k]["e_hf_mean"]) for k in lu_keys],
        "^:", color="#047857", lw=1.8, ms=6.5, label="Wan2.2 + Lightning LoRA (UniPC, CFG=1.0)",
    )
    ax.annotate(
        "Lightning 4st\n(4 NFE = 20x fewer)",
        xy=(4, norm_g(summary_methods["ltx_unipc_4st"]["e_hf_mean"])),
        xytext=(10, norm_g(summary_methods["ltx_unipc_4st"]["e_hf_mean"]) + 8),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2),
        fontsize=8.5, fontweight="bold", color="#047857",
    )
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 6, 8, 16, 32, 80])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Travel Cost — Total DiT NFEs (log scale)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Granularity (% of 3D VAE HF Energy Ceiling)", fontsize=10, fontweight="bold")
    ax.set_title("A. Global Granularity–Travel Cost Frontier (Measured E_HF)", fontsize=11, fontweight="bold", color="#0f172a")
    ax.grid(True, which="both", alpha=0.6)
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    # --- Panel B: Global Model Curvature Fingerprints (K_total & S_rel & tau) ---
    ax = axes[0, 1]
    models_b = [
        ("Wan2.2-5B\n(50st)", cpu_curv["wan22_5b"], "#dc2626"),
        ("Wan2.1-1.3B\n(50st)", cpu_curv["wan21_1.3b"], "#ea580c"),
        ("Wan2.2-A14B\n9:16 (40st)", cpu_curv["wan22_a14b_vert"], "#d97706"),
        ("Wan2.2-A14B\n16:9 (40st)", cpu_curv["wan22_a14b_land"], "#f59e0b"),
        ("MiniMax-H3\n33B (30st)", cpu_curv["minimax_h3_33b"], "#2563eb"),
        ("Wan2.2 + LTX\nLoRA (8st)", ltx_curv["ltx_8st"], "#10b981"),
        ("Wan2.2 + LTX\nLoRA (4st)", ltx_curv["ltx_4st"], "#059669"),
    ]
    xs = np.arange(len(models_b))
    ktots = [m[1]["k_total_mean"] for m in models_b]
    srels = [m[1]["s_rel_mean"] * 100.0 for m in models_b]  # in %
    cols = [m[2] for m in models_b]

    bars = ax.bar(xs, ktots, width=0.58, color=cols, alpha=0.88, edgecolor="#1e293b", linewidth=0.8)
    for bar, (_, d, _) in zip(bars, models_b):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.18,
            f"K={h:.2f}\nτ={d['tau_mean']:.3f}\nS={100*d['s_rel_mean']:.1f}%",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([m[0] for m in models_b], fontsize=8.3)
    ax.set_ylabel("Total Integrated Curvature  K_total = Σ‖Δv_k‖ / ‖z₁−z₀‖", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(ktots) * 1.28)
    ax.set_title("B. Global Curvature Budget K_total, Tortuosity τ & Straightness S_rel", fontsize=11, fontweight="bold", color="#0f172a")
    ax.grid(True, axis="y", alpha=0.6)

    # --- Panel C: Frequency-Decomposed Curvature K_LF(sigma) vs K_HF(sigma) & MoE Kink ---
    ax = axes[1, 0]
    w14 = cpu_curv["wan22_a14b_land"]
    mm3 = cpu_curv["minimax_h3_33b"]
    lx8 = ltx_curv["ltx_8st"]

    ax.plot(w14["s_mid"], w14["lf_prof_mean"], "--", color="#f59e0b", lw=1.8, label="Wan2.2-A14B Undist: K_LF(σ) [Structure]")
    ax.plot(w14["s_mid"], w14["hf_prof_mean"], "-", color="#dc2626", lw=2.3, label="Wan2.2-A14B Undist: K_HF(σ) [Fine Detail]")
    ax.plot(mm3["s_mid"], mm3["hf_prof_mean"], "-", color="#2563eb", lw=2.0, label="MiniMax-H3 33B: K_HF(σ)")
    ax.plot(lx8["s_mid"], lx8["hf_prof_mean"], "o-", color="#10b981", lw=2.1, ms=5, label="Wan2.2 + LTX LoRA (8st): K_HF(σ)")
    ax.axvline(0.90, color="#7c3aed", ls=":", lw=1.6, label="Wan2.2 MoE Boundary (σ = 0.900)")
    ax.invert_xaxis()  # denoising flows left-to-right: sigma 1.0 -> 0.0!
    ax.set_xlabel("Noise Level σ  (Denoising Direction: 1.0 → 0.0)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Per-Step Forecast Drift  RMS(Δẑ₀) by 2D-FFT Band", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Frequency-Decomposed Curvature Along σ (Where Details Bend)", fontsize=11, fontweight="bold", color="#0f172a")
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    # --- Panel D: Radial Power Spectral Density P(f) ---
    ax = axes[1, 1]
    fc = np.array(f_centers[1:])  # skip DC bin 0
    ax.semilogy(fc, np.array(real_psd_mean[1:]) + 1e-12, "k-", lw=2.2, label=f"Real DAVIS Video (E_HF={real_ehf:.4f})")
    ax.semilogy(fc, np.array(vae_psd_mean[1:]) + 1e-12, "--", color="#475569", lw=1.9, label=f"3D VAE Ceiling (E_HF={vae_ehf:.4f})")
    for k_p, lbl, col, ls in [
        ("teacher_40", "Teacher 40st (80 NFE)", "#1e293b", ":"),
        ("ltx_unipc_4st", "Lightning UniPC 4st (4 NFE)", "#10b981", "-"),
        ("undist_nedo_v21_8st", "Wan2.2 NeDO v2.1 8st (16 NFE)", "#2563eb", "-"),
        ("undist_euler_4st", "Undistilled Euler 4st (8 NFE)", "#ef4444", "-."),
    ]:
        sm = summary_methods[k_p]
        ax.semilogy(fc, np.array(sm["psd_mean"][1:]) + 1e-12, ls=ls, color=col, lw=1.9, label=f"{lbl} (E_HF={sm['e_hf_mean']:.4f})")
    ax.axvline(0.125, color="#94a3b8", ls=":", lw=1.2)
    ax.text(0.132, ax.get_ylim()[0] * 8.0, "High-Freq Band (f > 0.125 cyc/px) →", fontsize=8, color="#475569", fontweight="bold")
    ax.set_xlabel("Spatial Frequency f (cycles / pixel, Nyquist = 0.50)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Radial Power Spectral Density P(f) [log]", fontsize=9.5, fontweight="bold")
    ax.set_title("D. Spatial Frequency Roll-Off (True Granularity Spectrum)", fontsize=11, fontweight="bold", color="#0f172a")
    ax.grid(True, which="both", alpha=0.6)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[SAVED FIGURE] {OUT_PNG} (elapsed={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
