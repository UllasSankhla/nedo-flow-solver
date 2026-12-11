"""Level 3 & Level 4 Validation Suite for NeDO-Flow."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_flow.baselines import solve_farneback, solve_pyramid_classical
from nedo_flow.energy import VariationalFlowEnergy, compute_flow_jacobian_det
from nedo_flow.model import NeDOFlowOptimizer
from nedo_flow.projections import diffeomorphic_truncate
from nedo_flow.synthetic import generate_synthetic_batch
from nedo_flow.viz import (
    flow_to_rgb,
    jacobian_foldover_rgb,
    residual_to_rgb,
    save_convergence_plot,
    save_iteration_strip,
)


def pick_best_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def interior_epe(flow: torch.Tensor, flow_gt: torch.Tensor, margin: int = 16) -> float:
    return float(
        torch.linalg.norm(
            flow[:, :, margin:-margin, margin:-margin] - flow_gt[:, :, margin:-margin, margin:-margin],
            dim=1,
        )
        .mean()
        .item()
    )


def foldover_pct(flow: torch.Tensor) -> float:
    det = compute_flow_jacobian_det(flow)
    return float((det <= 0.0).float().mean().item() * 100.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "outputs" / "nedo_flow_ckpt.pt"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    device = pick_best_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = NeDOFlowOptimizer(**cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded NeDO-Flow ({model.num_parameters():,} params) on {torch.cuda.get_device_name(device)}")

    energy_fn = VariationalFlowEnergy(lam_smooth=0.1, alpha_grad=0.5)

    # =========================================================================
    # Experiment 1: Convergence Efficiency vs Classical Solvers (Same Energy G)
    # =========================================================================
    print("\n=== Experiment 1: Convergence & Speed vs Baselines (256x256, batch=4) ===")
    torch.manual_seed(2026)
    img0, img1, flow_gt = generate_synthetic_batch(
        batch_size=4, h=256, w=256, max_disp=12.0, with_moving_object=True, device=device
    )
    pair = energy_fn.prepare_pair(img0, img1)
    e0, g0 = energy_fn.energy_and_grad(torch.zeros_like(flow_gt), pair)
    e_gt = energy_fn(flow_gt, pair).mean().item()
    print(f"  Zero flow : G={e0.mean().item():.5f} | ||g||_RMS={torch.sqrt((g0*g0).mean()).item():.2e}")
    print(f"  GT flow   : G={e_gt:.5f}")

    # Warmup NeDO
    model.solve_pyramid(energy_fn, img0, img1, num_levels=4, iters_per_level=5)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    nedo_5 = model.solve_pyramid(
        energy_fn, img0, img1, num_levels=4, iters_per_level=5, record_finest_trace=True
    )
    torch.cuda.synchronize()
    ms_nedo5 = (time.perf_counter() - t0) * 1000.0
    e_n5, g_n5 = energy_fn.energy_and_grad(nedo_5.flow, pair)

    adam_50 = solve_pyramid_classical(
        "adam", energy_fn, img0, img1, num_levels=4, iters_per_level=50, lr=0.25, record_finest_trace=True
    )
    e_a50, g_a50 = energy_fn.energy_and_grad(adam_50.flow, pair)

    lbfgs_25 = solve_pyramid_classical(
        "lbfgs", energy_fn, img0, img1, num_levels=4, iters_per_level=25, record_finest_trace=True
    )
    e_l25, g_l25 = energy_fn.energy_and_grad(lbfgs_25.flow, pair)

    farn = solve_farneback(img0, img1)
    e_fb, g_fb = energy_fn.energy_and_grad(farn.flow, pair)

    rows = [
        ("NeDO-Flow (5 iters/lvl)", e_n5.mean().item(), torch.sqrt((g_n5 * g_n5).mean()).item(), interior_epe(nedo_5.flow, flow_gt), foldover_pct(nedo_5.flow), ms_nedo5),
        ("Adam (50 iters/lvl)", e_a50.mean().item(), torch.sqrt((g_a50 * g_a50).mean()).item(), interior_epe(adam_50.flow, flow_gt), foldover_pct(adam_50.flow), adam_50.elapsed_ms),
        ("L-BFGS (25 iters/lvl)", e_l25.mean().item(), torch.sqrt((g_l25 * g_l25).mean()).item(), interior_epe(lbfgs_25.flow, flow_gt), foldover_pct(lbfgs_25.flow), lbfgs_25.elapsed_ms),
        ("Farneback (CPU)", e_fb.mean().item(), torch.sqrt((g_fb * g_fb).mean()).item(), interior_epe(farn.flow, flow_gt), foldover_pct(farn.flow), farn.elapsed_ms),
    ]
    for name, e_val, g_val, epe_val, fold_val, ms_val in rows:
        print(
            f"  {name:24s} | G={e_val:.5f} | ||g||_RMS={g_val:.2e} | "
            f"EPE={epe_val:.3f} px | fold={fold_val:.2f}% | {ms_val:6.1f} ms"
        )

    # Save Level 3 Visual Diagnostics
    save_iteration_strip(
        img0[0],
        img1[0],
        nedo_5.step_flows,
        out_dir / "iter_strip.png",
        flow_gt=flow_gt[0],
        title="NeDO-Flow Finest-Level Iterations (k=0..5) vs Ground Truth",
    )
    save_convergence_plot(
        {
            "NeDO-Flow (5 iters)": {"energies": nedo_5.energies, "grad_rms": nedo_5.grad_rms},
            "Adam (50 iters)": {"energies": adam_50.energies, "grad_rms": adam_50.grad_rms},
            "L-BFGS (25 iters)": {"energies": lbfgs_25.energies, "grad_rms": lbfgs_25.grad_rms},
        },
        out_dir / "convergence_curves.png",
        title="Finest-Level Convergence: NeDO-Flow vs Adam & L-BFGS (Same Energy G)",
    )

    # =========================================================================
    # Experiment 2: Test-Time Iteration Scaling (Trained at K=5, Tested K=1..20)
    # =========================================================================
    print("\n=== Experiment 2: Test-Time Iteration Scaling (Trained K=5) ===")
    for k in (1, 2, 5, 10, 20):
        tr = model.solve_pyramid(energy_fn, img0, img1, num_levels=4, iters_per_level=k)
        ek, gk = energy_fn.energy_and_grad(tr.flow, pair)
        print(
            f"  K={k:2d} iters/lvl | G={ek.mean().item():.5f} | "
            f"||g||_RMS={torch.sqrt((gk*gk).mean()).item():.2e} | EPE={interior_epe(tr.flow, flow_gt):.3f} px"
        )

    # =========================================================================
    # Experiment 3: Zero-Shot Stiffness Sweep (1000x lambda) & Resolution OOD
    # =========================================================================
    print("\n=== Experiment 3A: Zero-Shot Stiffness Sweep (trained lam in [0.02, 0.5]) ===")
    for lam in (0.005, 0.05, 0.1, 1.0, 5.0):
        e_init, g_init = energy_fn.energy_and_grad(torch.zeros_like(flow_gt), pair, lam_smooth=lam)
        tr = model.solve_pyramid(energy_fn, img0, img1, num_levels=4, iters_per_level=5, lam_smooth=lam)
        ek, gk = energy_fn.energy_and_grad(tr.flow, pair, lam_smooth=lam)
        ratio = ek.mean().item() / max(e_init.mean().item(), 1e-8)
        print(
            f"  lam={lam:5.3f} | G(0)={e_init.mean().item():.5f} -> G(NeDO)={ek.mean().item():.5f} "
            f"(ratio={ratio:.3f}) | ||g||_RMS={torch.sqrt((gk*gk).mean()).item():.2e}"
        )

    print("\n=== Experiment 3B: Zero-Shot Higher Resolution (480x854, trained on 256x256) ===")
    torch.manual_seed(777)
    hi0, hi1, hi_gt = generate_synthetic_batch(
        batch_size=1, h=480, w=854, max_disp=20.0, with_moving_object=True, device=device
    )
    pair_hi = energy_fn.prepare_pair(hi0, hi1)
    # Warmup
    model.solve_pyramid(energy_fn, hi0, hi1, num_levels=5, iters_per_level=5)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tr_hi = model.solve_pyramid(energy_fn, hi0, hi1, num_levels=5, iters_per_level=5)
    torch.cuda.synchronize()
    ms_hi = (time.perf_counter() - t0) * 1000.0
    e_hi0 = energy_fn(torch.zeros_like(hi_gt), pair_hi).mean().item()
    e_hi = energy_fn(tr_hi.flow, pair_hi).mean().item()
    print(
        f"  480x854 (5 levels x 5 iters): G(0)={e_hi0:.5f} -> G(NeDO)={e_hi:.5f} | "
        f"EPE={interior_epe(tr_hi.flow, hi_gt, margin=24):.3f} px | {ms_hi:.1f} ms ({1000.0/ms_hi:.1f} FPS)"
    )

    # =========================================================================
    # Experiment 4: Hard Constraint Integrity (Interleaved vs Post-Hoc DAT)
    # =========================================================================
    print("\n=== Experiment 4: Interleaved vs Post-Hoc Diffeomorphic Truncation ===")
    torch.manual_seed(333)
    s0, s1, s_gt = generate_synthetic_batch(
        batch_size=4, h=256, w=256, max_disp=18.0, with_moving_object=True, device=device
    )
    pair_s = energy_fn.prepare_pair(s0, s1)
    # Low smoothness weight encourages sharp shear & fold-overs at object boundaries
    lam_shear = 0.01

    tr_raw = model.solve_pyramid(
        energy_fn, s0, s1, num_levels=4, iters_per_level=5, lam_smooth=lam_shear
    )
    # Post-hoc truncation from 0 -> raw flow
    flow_post = diffeomorphic_truncate(torch.zeros_like(tr_raw.flow), tr_raw.flow, min_det=0.05)

    # Interleaved truncation inside every single NeDO step
    proj_fn = lambda u, du: diffeomorphic_truncate(u, du, min_det=0.05)
    tr_inter = model.solve_pyramid(
        energy_fn, s0, s1, num_levels=4, iters_per_level=5, lam_smooth=lam_shear, projection_fn=proj_fn
    )

    for label, fl in [
        ("Raw NeDO (no projection)", tr_raw.flow),
        ("Post-Hoc Truncation", flow_post),
        ("Interleaved Truncation", tr_inter.flow),
    ]:
        e_v = energy_fn(fl, pair_s, lam_smooth=lam_shear).mean().item()
        print(
            f"  {label:26s} | G={e_v:.5f} | EPE={interior_epe(fl, s_gt):.3f} px | "
            f"fold-overs={foldover_pct(fl):.3f}%"
        )

    # Save fold-over visual comparison
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    panels = [
        ("Raw NeDO", tr_raw.flow[0]),
        ("Post-Hoc Truncated", flow_post[0]),
        ("Interleaved Truncated", tr_inter.flow[0]),
    ]
    for idx, (title_p, fl0) in enumerate(panels):
        axes[0, idx].imshow(jacobian_foldover_rgb(fl0, min_det=0.0))
        axes[0, idx].set_title(f"{title_p}\nFold-overs: {foldover_pct(fl0.unsqueeze(0)):.2f}%")
        axes[0, idx].axis("off")

        axes[1, idx].imshow(residual_to_rgb(s0[0], s1[0], fl0))
        axes[1, idx].set_title(f"Warped Residual |I1(x+u)-I0|")
        axes[1, idx].axis("off")

    fig.suptitle("Interleaved vs Post-Hoc Diffeomorphic Truncation (Red = Fold-over det J <= 0)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "foldover_comparison.png", dpi=140)
    plt.close(fig)

    print(f"\nSaved visual diagnostics to {out_dir}/")


if __name__ == "__main__":
    main()
