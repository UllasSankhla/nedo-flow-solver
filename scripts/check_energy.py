"""Level 1 Sanity Checks: Gradient verification, diffeomorphic truncation, and synthetic recovery."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_flow.baselines import solve_pyramid_classical
from nedo_flow.energy import VariationalFlowEnergy, compute_flow_jacobian_det
from nedo_flow.model import NeDOFlowOptimizer
from nedo_flow.projections import diffeomorphic_truncate
from nedo_flow.synthetic import generate_synthetic_batch


def check_finite_diff_gradient(device: torch.device) -> None:
    torch.manual_seed(0)
    img0, img1, _ = generate_synthetic_batch(
        batch_size=1, h=32, w=32, max_disp=2.0, noise_std=0.0, illum_jitter=0.0, device=device
    )
    img0 = img0.double()
    img1 = img1.double()
    u = torch.randn((1, 2, 32, 32), device=device, dtype=torch.float64) * 0.5

    energy_fn = VariationalFlowEnergy(lam_smooth=0.1, alpha_grad=0.5)
    pair = energy_fn.prepare_pair(img0, img1)
    _, grad_auto = energy_fn.energy_and_grad(u, pair)

    eps = 1e-6
    max_rel = 0.0
    for _ in range(30):
        c = int(torch.randint(0, 2, (1,)).item())
        y = int(torch.randint(2, 30, (1,)).item())
        x = int(torch.randint(2, 30, (1,)).item())
        u_p = u.clone()
        u_m = u.clone()
        u_p[0, c, y, x] += eps
        u_m[0, c, y, x] -= eps
        g_fd = (energy_fn(u_p, pair) - energy_fn(u_m, pair)).item() * (32 * 32) / (2.0 * eps)
        g_ag = grad_auto[0, c, y, x].item()
        rel = abs(g_fd - g_ag) / max(abs(g_fd), abs(g_ag), 1e-9)
        max_rel = max(max_rel, rel)

    print(f"[Check 1] Autograd vs Finite-Diff max relative error: {max_rel:.2e} (expect < 1e-5)")
    assert max_rel < 1e-5, f"Gradient mismatch too large: {max_rel}"


def check_diffeomorphic_truncation(device: torch.device) -> None:
    torch.manual_seed(1)
    u = torch.zeros((2, 2, 64, 64), device=device)
    # Deliberately violent step that creates massive fold-overs
    du = torch.randn((2, 2, 64, 64), device=device) * 4.0
    det_raw = compute_flow_jacobian_det(u + du)
    raw_bad = float((det_raw <= 0.0).float().mean().item() * 100.0)

    u_trunc = diffeomorphic_truncate(u, du, min_det=0.05)
    det_trunc = compute_flow_jacobian_det(u_trunc)
    trunc_bad = float((det_trunc <= 0.0).float().mean().item() * 100.0)
    min_det_val = float(det_trunc.min().item())

    print(
        f"[Check 2] Diffeomorphic Truncation: raw fold-overs={raw_bad:.2f}% -> "
        f"truncated fold-overs={trunc_bad:.2f}% (min det={min_det_val:.4f})"
    )
    assert trunc_bad == 0.0, f"Fold-overs remain after truncation: {trunc_bad}%"


def check_synthetic_recovery(device: torch.device) -> None:
    torch.manual_seed(42)
    img0, img1, flow_gt = generate_synthetic_batch(
        batch_size=2,
        h=128,
        w=128,
        max_disp=8.0,
        with_moving_object=False,
        noise_std=0.0,
        illum_jitter=0.0,
        device=device,
    )
    energy_fn = VariationalFlowEnergy(lam_smooth=0.05, alpha_grad=0.5)
    pair = energy_fn.prepare_pair(img0, img1)

    e_zero = energy_fn(torch.zeros_like(flow_gt), pair).mean().item()
    e_gt = energy_fn(flow_gt, pair).mean().item()

    res_adam = solve_pyramid_classical(
        "adam", energy_fn, img0, img1, num_levels=4, iters_per_level=60, lr=0.25
    )
    e_adam = energy_fn(res_adam.flow, pair).mean().item()
    # Ignore 8px border where backward warp hits border padding
    epe_adam = torch.linalg.norm(res_adam.flow[:, :, 8:-8, 8:-8] - flow_gt[:, :, 8:-8, 8:-8], dim=1).mean().item()

    res_lbfgs = solve_pyramid_classical(
        "lbfgs", energy_fn, img0, img1, num_levels=4, iters_per_level=25
    )
    e_lbfgs = energy_fn(res_lbfgs.flow, pair).mean().item()
    epe_lbfgs = torch.linalg.norm(res_lbfgs.flow[:, :, 8:-8, 8:-8] - flow_gt[:, :, 8:-8, 8:-8], dim=1).mean().item()

    print(f"[Check 3] Synthetic Known-Flow Recovery (128x128, max_disp=8px):")
    print(f"          G(0)     = {e_zero:.5f} | G(GT)    = {e_gt:.5f}")
    print(f"          Adam     = {e_adam:.5f} | EPE={epe_adam:.3f} px | {res_adam.elapsed_ms:.1f} ms")
    print(f"          L-BFGS   = {e_lbfgs:.5f} | EPE={epe_lbfgs:.3f} px | {res_lbfgs.elapsed_ms:.1f} ms")
    assert epe_adam < 0.5 and epe_lbfgs < 0.5, f"Recovery EPE too high: adam={epe_adam}, lbfgs={epe_lbfgs}"


def check_model_footprint_and_speed(device: torch.device) -> None:
    model = NeDOFlowOptimizer(hidden_dim=48, h_his=3, dilations=(1, 2, 4, 1)).to(device).eval()
    n_params = model.num_parameters()
    energy_fn = VariationalFlowEnergy(lam_smooth=0.1, alpha_grad=0.5)

    img0 = torch.rand((1, 3, 480, 854), device=device)
    img1 = torch.rand((1, 3, 480, 854), device=device)

    # Warmup
    model.solve_pyramid(energy_fn, img0, img1, num_levels=4, iters_per_level=5)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(10):
        model.solve_pyramid(energy_fn, img0, img1, num_levels=4, iters_per_level=5)
    torch.cuda.synchronize()
    ms_480p = (time.perf_counter() - t0) * 1000.0 / 10.0

    # Also measure 1080p speed
    img0_hd = torch.rand((1, 3, 1080, 1920), device=device)
    img1_hd = torch.rand((1, 3, 1080, 1920), device=device)
    model.solve_pyramid(energy_fn, img0_hd, img1_hd, num_levels=4, iters_per_level=5)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        model.solve_pyramid(energy_fn, img0_hd, img1_hd, num_levels=4, iters_per_level=5)
    torch.cuda.synchronize()
    ms_1080p = (time.perf_counter() - t0) * 1000.0 / 5.0

    print(
        f"[Check 4] NeDOFlowOptimizer: {n_params:,} params | "
        f"480p = {ms_480p:.2f} ms ({1000.0/ms_480p:.1f} FPS) | "
        f"1080p = {ms_1080p:.2f} ms ({1000.0/ms_1080p:.1f} FPS)"
    )


def main() -> None:
    # Pick the GPU with the most VRAM (RTX 5090 is cuda:0 in PyTorch PCI order)
    best_idx = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    device = torch.device(f"cuda:{best_idx}")
    print(f"Running Level 1 Sanity Checks on {device} ({torch.cuda.get_device_name(device)})")
    check_finite_diff_gradient(device)
    check_diffeomorphic_truncation(device)
    check_synthetic_recovery(device)
    check_model_footprint_and_speed(device)
    print("ALL LEVEL 1 SANITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
