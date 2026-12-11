"""Option 3: 10-Clip Held-Out DAVIS Quantitative Benchmark + 5-Variant NeDO Ablation Study."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_diff.latent_energy import LatentConstraintSpec, LatentVideoProximalEnergy
from nedo_diff.video_optimizer import NeDOVideoOptimizer


def pick_best_device() -> torch.device:
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def build_eval_specs(val_latents: torch.Tensor, device: torch.device) -> list[tuple[str, LatentConstraintSpec]]:
    """Build deterministic multi-clip test tasks across all 10 held-out DAVIS clips."""
    torch.manual_seed(2026)
    specs = []
    n, c, t, h, w = val_latents.shape
    for i in range(n):
        z_clean = val_latents[i : i + 1].to(device)
        z_anchor = (z_clean + torch.randn_like(z_clean) * 0.9).clamp(-6.0, 6.0)
        # Task 1: Keyframe Bridging (frames 0 and T-1 observed)
        m_kf = torch.zeros((1, 1, t, h, w), device=device)
        m_kf[:, :, 0] = 1.0
        m_kf[:, :, -1] = 1.0
        specs.append(
            (
                "keyframe",
                LatentConstraintSpec(
                    z_anchor=z_anchor, w_prior=1.0, mask=m_kf, z_obs=z_clean, lam_mask=10.0, lam_temp=0.6
                ),
            )
        )
        # Task 2: Flow-Warped Motion Guidance (Frame 0 + smooth 16px-equiv motion field)
        m_f0 = torch.zeros((1, 1, t, h, w), device=device)
        m_f0[:, :, 0] = 1.0
        coarse_fl = torch.randn((t - 1, 2, 4, 4), device=device) * 2.0
        fl = torch.nn.functional.interpolate(coarse_fl, size=(h, w), mode="bilinear", align_corners=True).unsqueeze(0)
        specs.append(
            (
                "flow_warp",
                LatentConstraintSpec(
                    z_anchor=z_anchor,
                    w_prior=1.0,
                    mask=m_f0,
                    z_obs=z_clean,
                    lam_mask=10.0,
                    flow_lat=fl,
                    lam_temp=1.4,
                    coarse_warp_pool=2,
                ),
            )
        )
    return specs


def eval_adam_on_specs(energy_fn, specs, iters: int = 50, lr: float = 0.15):
    gs, rn, mss = [], [], []
    for _, spec in specs:
        z = spec.z_anchor.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad()
            energy_fn(z, spec).sum().backward()
            opt.step()
        torch.cuda.synchronize()
        mss.append((time.perf_counter() - t0) * 1000.0)
        e, g = energy_fn.energy_and_grad(z, spec)
        gs.append(e.item())
        rn.append(torch.sqrt((g * g).mean()).item())
    return float(np.mean(gs)), float(np.mean(rn)), float(np.mean(mss))


def eval_gd_on_specs(energy_fn, specs, iters: int = 50, lr: float = 0.05):
    gs, rn, mss = [], [], []
    for _, spec in specs:
        z = spec.z_anchor.clone().detach()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _, g = energy_fn.energy_and_grad(z, spec)
            z = (z - lr * g).detach()
        torch.cuda.synchronize()
        mss.append((time.perf_counter() - t0) * 1000.0)
        e, g = energy_fn.energy_and_grad(z, spec)
        gs.append(e.item())
        rn.append(torch.sqrt((g * g).mean()).item())
    return float(np.mean(gs)), float(np.mean(rn)), float(np.mean(mss))


def eval_nedo_ckpt(energy_fn, specs, ckpt_path: Path, device: torch.device, num_iters: int = 10):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = NeDOVideoOptimizer(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    # Warmup
    model.solve(energy_fn, specs[0][1], num_iters=num_iters, init_scale=0.5)
    gs, rn, mss = [], [], []
    for _, spec in specs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tr = model.solve(energy_fn, spec, num_iters=num_iters, init_scale=0.5)
        torch.cuda.synchronize()
        mss.append((time.perf_counter() - t0) * 1000.0)
        e, g = energy_fn.energy_and_grad(tr.latent, spec)
        gs.append(e.item())
        rn.append(torch.sqrt((g * g).mean()).item())
    return float(np.mean(gs)), float(np.mean(rn)), float(np.mean(mss)), model.num_parameters()


def main() -> None:
    device = pick_best_device()
    pack = torch.load(ROOT / "data" / "wan_davis_latents.pt", map_location="cpu", weights_only=True)
    val_lat = pack["latents"][-10:].float()  # All 10 held-out DAVIS val clips
    energy_fn = LatentVideoProximalEnergy(eps_temp=1e-2)
    specs = build_eval_specs(val_lat, device)

    e_init = [energy_fn(s.z_anchor, s).item() for _, s in specs]
    print(f"=== Option 3: 10-Clip Held-Out DAVIS Quantitative Benchmark ({len(specs)} tasks) ===")
    print(f"  Anchor Init (0 steps)       | G={np.mean(e_init):.4f}")

    # Classical baselines
    g_gd, r_gd, ms_gd = eval_gd_on_specs(energy_fn, specs, iters=50, lr=0.05)
    print(f"  GD (50 iters, lr=0.05)      | G={g_gd:.4f} | ||g||={r_gd:.3f} | {ms_gd:5.1f} ms")
    g_ad, r_ad, ms_ad = eval_adam_on_specs(energy_fn, specs, iters=50, lr=0.15)
    print(f"  Adam (50 iters, lr=0.15)    | G={g_ad:.4f} | ||g||={r_ad:.3f} | {ms_ad:5.1f} ms")

    # Train 5 ablations (400 steps each -> ~30s each on RTX 5090) and evaluate identically
    ablation_dir = ROOT / "outputs" / "ablations"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        ("Full Flow-Aligned NeDO (10 it)", ROOT / "outputs" / "nedo_wan_flow_aligned_ckpt.pt", None),
        ("Ablation: No Flow-Align", ablation_dir / "ab_no_flow.pt", ["--no-flow-align"]),
        ("Ablation: No Spatial Scale", ablation_dir / "ab_no_scale.pt", ["--no-scale-head"]),
        ("Ablation: No Local EMA", ablation_dir / "ab_no_ema.pt", ["--no-local-ema"]),
        ("Ablation: No Grad RMS Norm", ablation_dir / "ab_no_gnorm.pt", ["--no-grad-norm"]),
        ("Ablation: No History (h=0)", ablation_dir / "ab_h0.pt", ["--h-his", "0"]),
    ]

    for label, ckpt_path, extra_flags in variants:
        if extra_flags is not None:
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "train_nedo_diff.py"),
                "--steps",
                "400",
                "--batch-size",
                "8",
                "--num-iters",
                "10",
                "--log-every",
                "400",
                "--out",
                str(ckpt_path),
            ] + extra_flags
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        g_v, r_v, ms_v, n_p = eval_nedo_ckpt(energy_fn, specs, ckpt_path, device, num_iters=10)
        print(
            f"  {label:28s} | G={g_v:.4f} | ||g||={r_v:.3f} | {ms_v:5.1f} ms "
            f"({ms_ad/ms_v:.2f}x vs Adam) | {n_p:,} params"
        )


if __name__ == "__main__":
    main()
