#!/usr/bin/env python3
"""Step 3: MiniMax-H3 v2 InnerRefiner Perceptual Audit on RTX 4080 (~3 min, 0 DiT needed!).

Evaluates Offline vs DAgger vs FULL (+InnerRefiner) on all 8 held-out MiniMax-H3 validation
trajectories (4 FL2VA I2V + 4 T2VA) through the real MiniMax-H3 Video VAE + VGG-16 perceptual
distance + 2D-FFT banding + sharpness retention + min-frame & last-half PSNR.
"""

from __future__ import annotations

import gc
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.minimax_h3_engine import decode_minimax_h3_video, load_minimax_h3_video_vae
from nedo_diff.ode_solver import make_minimax_h3_sigmas
from nedo_diff.ode_solver_omni_v2 import NeDOOmniODESolverV2
from nedo_diff.ode_solver_v2 import SolverHistoryV2
from scripts.validate_wan22_vertical_and_ood_4080 import (
    VGG16Perceptual,
    compute_pairwise_metrics,
    compute_video_intrinsic_artifacts,
    save_comparison_grid,
)

CKPT_OFFLINE = "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_offline.pt"
CKPT_DAGGER = "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_dagger.pt"
CKPT_SHARP = "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_sharp.pt"
OUT_JSON = Path("/mnt/disk2/deflow/outputs/minimax_h3_v2_refiner_perceptual_audit.json")
OUT_DIR = Path("/mnt/disk2/deflow/outputs")


def interp_teacher_velocity(vv_traj: torch.Tensor, sv_teacher: torch.Tensor, s_cur: float) -> torch.Tensor:
    """Linear interpolation of 30-step teacher velocity field at arbitrary sigma s_cur."""
    # sv_teacher is descending [1.0 -> 0.0], len 31; vv_traj has len 30 corresponding to sv_teacher[:-1]
    s_grid = sv_teacher[:-1].float()  # [30], descending
    if s_cur >= float(s_grid[0]):
        return vv_traj[0].float()
    if s_cur <= float(s_grid[-1]):
        return vv_traj[-1].float()
    # Find index i where s_grid[i] >= s_cur >= s_grid[i+1]
    diffs = (s_grid - s_cur)
    idx = int(torch.where(diffs >= 0)[0][-1].item())
    idx = min(idx, len(s_grid) - 2)
    s0, s1 = float(s_grid[idx]), float(s_grid[idx + 1])
    w = (s0 - s_cur) / max(s0 - s1, 1e-6)
    return (1.0 - w) * vv_traj[idx].float() + w * vv_traj[idx + 1].float()


@torch.no_grad()
def offline_rollout_video(
    solver: NeDOOmniODESolverV2,
    traj: dict,
    num_steps: int,
    apply_refiner: bool,
    device: str = "cuda:0",
    use_learned_sigmas: bool = True,
) -> torch.Tensor:
    sv_t = traj["sv"].float()
    vv_t = traj["vv_traj"]  # [30, 24, T, H, W]
    zv_t = traj["zv_traj"]  # [31, 24, T, H, W]
    is_i2v = bool(traj.get("is_i2v", False))

    if use_learned_sigmas:
        sv, _ = solver.get_learned_sigmas(num_steps)
        sv = sv.to(device)
    else:
        sv, _ = make_minimax_h3_sigmas(num_steps + 1, shift=12.0)
        sv = sv.to(device)

    z = zv_t[0:1].float().to(device).clone()
    is_i2v_t = torch.tensor([1.0 if is_i2v else 0.0], device=device, dtype=torch.float32)
    hist = SolverHistoryV2()

    for k in range(num_steps):
        s_cur, s_nxt = sv[k], sv[k + 1]
        v_cur = interp_teacher_velocity(vv_t, sv_t, float(s_cur.item())).unsqueeze(0).to(device)
        z_next, v_eff, s_glob = solver.step_video(
            z_t=z, v_pred=v_cur, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
            is_i2v=is_i2v_t, v_hist=hist.v_hist, veff_hist=hist.veff_hist,
            h_hist=hist.h_hist, rid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
        )
        h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
        rid = 1 if float(s_cur.item()) < solver.sigma_split else 0
        hist.push(v_cur, v_eff, h_k, rid, s_glob, max_his=3)
        z = z_next

    if apply_refiner and solver.inner_refiner is not None:
        z = solver.refine_final(z)
    return z.cpu()


@torch.no_grad()
def euler_rollout_video(traj: dict, num_steps: int, device: str = "cuda:0") -> torch.Tensor:
    sv_t = traj["sv"].float()
    vv_t = traj["vv_traj"]
    zv_t = traj["zv_traj"]
    sv, _ = make_minimax_h3_sigmas(num_steps + 1, shift=12.0)
    sv = sv.to(device)
    z = zv_t[0:1].float().to(device).clone()
    for k in range(num_steps):
        s_cur, s_nxt = sv[k], sv[k + 1]
        v_cur = interp_teacher_velocity(vv_t, sv_t, float(s_cur.item())).unsqueeze(0).to(device)
        z = z + (s_cur - s_nxt) * v_cur
    return z.cpu()


def decode_u8(vae, z_lat: torch.Tensor, l_mean, l_std) -> np.ndarray:
    vid = decode_minimax_h3_video(vae, z_lat.to("cuda:0"), l_mean, l_std)  # [1, 3, T, H, W] in [0, 1]
    return (vid[0].permute(1, 2, 3, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[MiniMax-Refiner-Audit] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"
    t0 = time.perf_counter()

    def _load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = NeDOOmniODESolverV2(**ck["model_kwargs"]).to("cuda:0").eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        return m

    m_off = _load(CKPT_OFFLINE)
    m_dag = _load(CKPT_DAGGER)
    m_shp = _load(CKPT_SHARP)

    vae, l_mean, l_std = load_minimax_h3_video_vae(device="cuda:0")
    vgg = VGG16Perceptual("cuda:0")

    val_files = (
        [("i2v", p) for p in sorted(glob.glob("/mnt/disk2/deflow/data/minimax_h3_v2_i2v_trajs/val_*.pt"))]
        + [("t2va", p) for p in sorted(glob.glob("/mnt/disk2/deflow/data/minimax_h3_trajs/val_*.pt"))]
    )

    out = {"gpu": gpu_name, "per_clip": {}, "summary": {}}
    agg = {}

    for mode, fpath in val_files:
        traj = torch.load(fpath, map_location="cpu", weights_only=False)
        cname = f"{mode}_{Path(fpath).stem}"
        ref_lat = traj["zv_traj"][-1:].float()
        ref_vid = decode_u8(vae, ref_lat, l_mean, l_std)
        t_intr = compute_video_intrinsic_artifacts(ref_vid)

        clip_res = {"mode": mode, "teacher_intrinsic": t_intr, "methods": {}}
        decoded_for_strip = [("Teacher 30st", ref_vid)]

        for n_steps in (8, 6):
            configs = [
                (f"euler_{n_steps}st", euler_rollout_video(traj, n_steps)),
                (f"offline_{n_steps}st", offline_rollout_video(m_off, traj, n_steps, apply_refiner=False)),
                (f"dagger_{n_steps}st_noref", offline_rollout_video(m_dag, traj, n_steps, apply_refiner=False)),
                (f"sharp_{n_steps}st_noref", offline_rollout_video(m_shp, traj, n_steps, apply_refiner=False)),
                (f"sharp_{n_steps}st_WITH_refiner", offline_rollout_video(m_shp, traj, n_steps, apply_refiner=True)),
            ]
            for tag, lat in configs:
                vid = decode_u8(vae, lat, l_mean, l_std)
                pm = compute_pairwise_metrics(vid, ref_vid, lat, ref_lat, vgg)
                clip_res["methods"][tag] = pm
                k_agg = f"{mode}_{tag}"
                agg.setdefault(k_agg, []).append(pm)
                if n_steps == 8 and cname in ("i2v_val_01_hike", "t2va_val_00"):
                    decoded_for_strip.append((f"{tag}\nVGG {pm['vgg_dist']:.3f} | P {pm['psnr_mean']:.1f}", vid))

        if len(decoded_for_strip) > 1:
            save_comparison_grid(OUT_DIR / f"audit_minimax_refiner_{cname}.png", f"MiniMax-H3 InnerRefiner Perceptual Audit — {cname} (8st)", decoded_for_strip)
        out["per_clip"][cname] = clip_res
        print(f"  Audited {cname} (8st & 6st)", flush=True)

    # Aggregate means per (mode, method)
    for k_agg, rows in sorted(agg.items()):
        keys = ["lat_rmse", "psnr_mean", "psnr_last_half", "psnr_min", "ssim_mean", "vgg_dist", "sharp_retention", "hband_ratio_vs_teacher", "temp_flicker_err"]
        mean_d = {kk: round(float(np.mean([r[kk] for r in rows])), 4) for kk in keys}
        out["summary"][k_agg] = mean_d
        print(
            f"  [{k_agg:34s}] RMSE={mean_d['lat_rmse']:.4f} | PSNR={mean_d['psnr_mean']:.2f} (min={mean_d['psnr_min']:.2f}) | "
            f"SSIM={mean_d['ssim_mean']:.4f} | VGG={mean_d['vgg_dist']:.4f} | shRet={mean_d['sharp_retention']:.3f} | fErr={mean_d['temp_flicker_err']:.2f}",
            flush=True,
        )

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[MiniMax-Refiner-Audit] DONE in {out['elapsed_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
