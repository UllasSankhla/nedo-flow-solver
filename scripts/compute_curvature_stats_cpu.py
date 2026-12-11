#!/usr/bin/env python3
"""Compute exact global Flow-Matching Curvature & Frequency-Decomposed Curvature metrics
from saved real trajectories across Wan2.1-1.3B, Wan2.2-5B, Wan2.2-A14B FP8, and MiniMax-H3 33B.

Formulas implemented:
  1. Path Tortuosity:            tau = sum_k ||z_{k+1} - z_k||_2 / ||z_0 - z_1||_2
  2. RF Straightness Error:      S_rel = mean_k ||(z_1 - z_0) - v_eff_k||_2^2 / ||z_1 - z_0||_2^2
     (sign-normalized so v_eff points in the same direction as z_1 - z_0 regardless of convention!)
  3. Total Integrated Curvature: K_total = sum_{k=1}^{N-1} ||v_k - v_{k-1}||_2 / ||z_1 - z_0||_2
  4. Turning Angle profile:      theta_k = arccos(<v_k, v_{k-1}> / (||v_k|| ||v_{k-1}||)) in degrees
  5. Frequency-Decomposed Drift: Delta_z0(k) = z_hat0(k) - z_hat0(k-1), split via 2D FFT into
     Low-Frequency K_LF(sigma) (radial f <= 0.25 Nyquist) and High-Frequency K_HF(sigma) (f > 0.25 Nyquist).
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import torch


def fft_lf_hf_rms(tensor_cthw: torch.Tensor, cutoff_frac: float = 0.25) -> tuple[float, float]:
    """Split a [C, T, H, W] latent delta into radial Low-Freq and High-Freq RMS via 2D FFT."""
    x = tensor_cthw.float()
    C, T, H, W = x.shape
    F2 = torch.fft.fft2(x, norm="ortho")
    fy = torch.fft.fftfreq(H).view(1, 1, H, 1)
    fx = torch.fft.fftfreq(W).view(1, 1, 1, W)
    rad = torch.sqrt(fy * fy + fx * fx)  # max ~ 0.707, Nyquist along axis = 0.5
    mask_lf = rad <= (0.5 * cutoff_frac)
    e_lf = (F2.abs().pow(2) * mask_lf).sum().item()
    e_hf = (F2.abs().pow(2) * (~mask_lf)).sum().item()
    n_elem = float(C * T * H * W)
    return math.sqrt(e_lf / n_elem), math.sqrt(e_hf / n_elem)


def analyze_trajectory(z_traj: torch.Tensor, v_eff: torch.Tensor, sigmas: torch.Tensor, v_sign: float = 1.0) -> dict:
    """
    z_traj: [N+1, C, T, H, W] from sigma_0=1.0 (noise z_1) to sigma_N=0.0 (clean z_0)
    v_eff:  [N,   C, T, H, W] velocity at each step k
    sigmas: [N+1] descending from ~1.0 to 0.0
    v_sign: +1 if dz = (sigma_{k+1} - sigma_k) * v (Wan: z_0 = z_1 - v => v ~ z_1 - z_0),
            -1 if dz = (sigma_k - sigma_{k+1}) * v (MiniMax: z_0 = z_1 + v => v ~ z_0 - z_1).
    """
    z = z_traj.float()
    v = v_eff.float() * v_sign  # oriented so v ~ (z_1 - z_0), i.e., z_hat0 = z_k - sigma_k * v_k
    s = sigmas.float()
    N = v.shape[0]

    chord = z[0] - z[-1]  # z_1 - z_0
    chord_norm = float(chord.norm().item()) + 1e-8

    # 1. Path Tortuosity
    dz = z[1:] - z[:-1]
    path_len = float(dz.flatten(1).norm(dim=1).sum().item())
    tau = path_len / chord_norm

    # 2. Rectified Flow Straightness Error S_rel
    diff_sq = (v - chord.unsqueeze(0)).flatten(1).pow(2).sum(dim=1)  # [N]
    # Weight by step size |ds| so integral is schedule-invariant!
    ds = (s[:-1] - s[1:]).abs()
    ds_w = ds / (ds.sum() + 1e-8)
    s_rel_weighted = float((diff_sq * ds_w).sum().item()) / (chord_norm ** 2)
    s_rel_unweighted = float(diff_sq.mean().item()) / (chord_norm ** 2)

    # 3. Integrated Curvature K_total (normalized by chord_norm) & per-step turning angle theta_k
    dv = v[1:] - v[:-1]  # [N-1, ...]
    dv_norms = dv.flatten(1).norm(dim=1)
    k_total = float(dv_norms.sum().item()) / chord_norm

    v_flat = v.flatten(1)
    v_norms = v_flat.norm(dim=1).clamp(min=1e-8)
    cos_sim = (v_flat[1:] * v_flat[:-1]).sum(dim=1) / (v_norms[1:] * v_norms[:-1])
    cos_sim = cos_sim.clamp(-1.0, 1.0)
    thetas_deg = (torch.acos(cos_sim) * (180.0 / math.pi)).tolist()

    # 4. Frequency-decomposed clean-forecast drift Delta_z0(k) = z_hat0(k) - z_hat0(k-1)
    # z_hat0(k) = z[k] - s[k] * v[k]
    z_hat0 = z[:-1] - s[:-1].view(N, 1, 1, 1, 1) * v
    dz0 = z_hat0[1:] - z_hat0[:-1]  # [N-1, C, T, H, W]
    lf_prof, hf_prof = [], []
    for k in range(N - 1):
        lf_k, hf_k = fft_lf_hf_rms(dz0[k])
        lf_prof.append(lf_k)
        hf_prof.append(hf_k)

    # Sigma midpoints for step transitions k -> k+1
    s_mid = (0.5 * (s[1:-1] + s[:-2])).tolist()
    return {
        "tau": tau,
        "s_rel": s_rel_weighted,
        "s_rel_unweighted": s_rel_unweighted,
        "k_total": k_total,
        "theta_mean_deg": float(np.mean(thetas_deg)),
        "theta_max_deg": float(np.max(thetas_deg)),
        "k_lf_sum": float(np.sum(lf_prof)),
        "k_hf_sum": float(np.sum(hf_prof)),
        "hf_share": float(np.sum(hf_prof) / (np.sum(lf_prof) + np.sum(hf_prof) + 1e-8)),
        "s_mid": s_mid,
        "thetas_deg": thetas_deg,
        "lf_prof": lf_prof,
        "hf_prof": hf_prof,
    }


def aggregate_model(name: str, files: list[str], loader_fn, max_files: int = 16) -> dict:
    recs = []
    for fp in files[:max_files]:
        z, v, s, v_sign = loader_fn(fp)
        recs.append(analyze_trajectory(z, v, s, v_sign=v_sign))
    out = {
        "name": name,
        "n_clips": len(recs),
        "n_steps": len(recs[0]["s_mid"]) + 1,
        "tau_mean": round(float(np.mean([r["tau"] for r in recs])), 4),
        "tau_std": round(float(np.std([r["tau"] for r in recs])), 4),
        "s_rel_mean": round(float(np.mean([r["s_rel"] for r in recs])), 4),
        "s_rel_std": round(float(np.std([r["s_rel"] for r in recs])), 4),
        "k_total_mean": round(float(np.mean([r["k_total"] for r in recs])), 4),
        "k_total_std": round(float(np.std([r["k_total"] for r in recs])), 4),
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
    print(
        f"[{name:30s}] n={out['n_clips']:2d} ({out['n_steps']:2d}st) | "
        f"tau={out['tau_mean']:.4f} | S_rel={out['s_rel_mean']:.4f} | K_tot={out['k_total_mean']:.3f} | "
        f"theta_avg={out['theta_mean_deg']:5.2f} deg (max={out['theta_max_deg']:5.2f}) | "
        f"K_LF={out['k_lf_sum']:.3f}, K_HF={out['k_hf_sum']:.3f} (HF%={100*out['hf_share']:.1f}%)",
        flush=True,
    )
    return out


def main():
    def load_wan(fp, gs_default=5.0):
        d = torch.load(fp, map_location="cpu", weights_only=False)
        gs = float(d.get("guidance_scale", gs_default))
        vc, vu = d["v_cond"].float(), d["v_uncond"].float()
        v = vu + gs * (vc - vu)
        return d["z_traj"], v, d["sigmas"], +1.0

    def load_minimax(fp):
        d = torch.load(fp, map_location="cpu", weights_only=False)
        # MiniMax uses velocity_sign = +1 in z_{k+1} = z_k + (s_k - s_{k+1}) * v => z_0 = z_1 + v => v ~ z_0 - z_1
        # Verify sign automatically from dot(v_mean, z_1 - z_0)
        z = d["zv_traj"].float()
        v = d["vv_traj"].float()
        chord = z[0] - z[-1]
        dot = float((v.mean(dim=0) * chord).sum().item())
        sign = +1.0 if dot >= 0 else -1.0
        return z, v, d["sv"], sign

    results = {}
    results["wan21_1.3b"] = aggregate_model(
        "Wan2.1-T2V-1.3B (50st)", sorted(glob.glob("/mnt/disk2/deflow/data/wan_trajs/*.pt")),
        lambda p: load_wan(p, 5.0), max_files=16,
    )
    results["wan22_5b"] = aggregate_model(
        "Wan2.2-TI2V-5B (50st)", sorted(glob.glob("/mnt/disk2/deflow/data/wan22_i2v_trajs/*.pt")),
        lambda p: load_wan(p, 5.0), max_files=16,
    )
    results["wan22_a14b_land"] = aggregate_model(
        "Wan2.2-A14B FP8 16:9 (40st)", sorted(glob.glob("/mnt/disk2/deflow/data/wan22_a14b_fp8_trajs/*.pt")),
        lambda p: load_wan(p, 3.5), max_files=16,
    )
    results["wan22_a14b_vert"] = aggregate_model(
        "Wan2.2-A14B FP8 9:16 (40st)", sorted(glob.glob("/mnt/disk2/deflow/data/wan22_a14b_v21_multibucket_trajs/mb_*vert17*.pt")),
        lambda p: load_wan(p, 3.5), max_files=16,
    )
    mm_files = [f for f in sorted(glob.glob("/mnt/disk2/deflow/data/minimax_h3_v2_i2v_trajs/*.pt")) if "cache" not in f]
    results["minimax_h3_33b"] = aggregate_model(
        "MiniMax-H3 33B INT8 (30st)", mm_files, load_minimax, max_files=16,
    )

    out_path = Path("/mnt/disk2/deflow/outputs/global_curvature_stats_cpu.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
