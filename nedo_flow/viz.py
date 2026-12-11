"""Visual diagnostics for optical flow: HSV wheel, warped residuals, fold-overs, plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .energy import compute_flow_jacobian_det, warp_image


def flow_to_rgb(flow: torch.Tensor, max_rad: Optional[float] = None) -> np.ndarray:
    """Convert single flow tensor [2, H, W] to RGB uint8 image [H, W, 3] using HSV color wheel."""
    f = flow.detach().cpu().numpy()
    u, v = f[0], f[1]
    rad = np.sqrt(u * u + v * v)
    if max_rad is None:
        max_rad = max(float(np.percentile(rad, 99.0)), 1e-3)
    ang = np.arctan2(v, u)  # [-pi, pi]

    hsv = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ((ang + np.pi) / (2.0 * np.pi) * 179.0).astype(np.uint8)
    hsv[..., 1] = np.clip(rad / max_rad * 255.0, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def residual_to_rgb(img0: torch.Tensor, img1: torch.Tensor, flow: torch.Tensor, gain: float = 3.0) -> np.ndarray:
    """Compute amplified photometric residual |I1(x+u) - I0(x)| [H, W, 3] uint8."""
    warped = warp_image(img1.unsqueeze(0), flow.unsqueeze(0))[0]
    err = (warped - img0).abs().mean(dim=0).detach().cpu().numpy()
    vis = np.clip(err * gain, 0.0, 1.0)
    return (np.stack([vis, vis, vis], axis=-1) * 255.0).astype(np.uint8)


def jacobian_foldover_rgb(flow: torch.Tensor, min_det: float = 0.0) -> np.ndarray:
    """Visualize det(I + grad u): grayscale for valid cells, bright red where det <= min_det."""
    det = compute_flow_jacobian_det(flow.unsqueeze(0))[0, 0].detach().cpu().numpy()
    gray = np.clip(det / 2.0, 0.0, 1.0)
    rgb = np.stack([gray, gray, gray], axis=-1)
    bad = det <= min_det
    rgb[bad] = np.array([1.0, 0.05, 0.05])
    return (rgb * 255.0).astype(np.uint8)


def save_iteration_strip(
    img0: torch.Tensor,
    img1: torch.Tensor,
    step_flows: List[torch.Tensor],
    out_path: str | Path,
    flow_gt: Optional[torch.Tensor] = None,
    title: str = "NeDO-Flow Per-Iteration Progress",
) -> None:
    """Save 2-row visual strip: Row 1 = HSV flow, Row 2 = Warped residual |I1(x+u) - I0|."""
    n_steps = len(step_flows)
    cols = n_steps + (1 if flow_gt is not None else 0)
    fig, axes = plt.subplots(2, cols, figsize=(3.0 * cols, 6.2))
    if cols == 1:
        axes = axes[:, None]

    # Shared color scale across all panels for fair visual comparison
    ref_flow = flow_gt if flow_gt is not None else step_flows[-1]
    ref_rad = torch.sqrt(ref_flow[0] ** 2 + ref_flow[1] ** 2)
    max_rad = max(float(torch.quantile(ref_rad, 0.99).item()), 1.0)

    for idx, fl in enumerate(step_flows):
        fl0 = fl[0] if fl.ndim == 4 else fl
        axes[0, idx].imshow(flow_to_rgb(fl0, max_rad=max_rad))
        axes[0, idx].set_title(f"Iter k={idx}")
        axes[0, idx].axis("off")

        axes[1, idx].imshow(residual_to_rgb(img0, img1, fl0))
        axes[1, idx].set_title(f"Residual k={idx}")
        axes[1, idx].axis("off")

    if flow_gt is not None:
        axes[0, -1].imshow(flow_to_rgb(flow_gt, max_rad=max_rad))
        axes[0, -1].set_title("Ground Truth")
        axes[0, -1].axis("off")

        axes[1, -1].imshow(residual_to_rgb(img0, img1, flow_gt))
        axes[1, -1].set_title("GT Residual")
        axes[1, -1].axis("off")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_convergence_plot(
    curves: Dict[str, Dict[str, List[float]]],
    out_path: str | Path,
    title: str = "Energy & Residual Convergence",
) -> None:
    """Plot energy G(u_k) and gradient RMS ||grad G|| across iterations for multiple solvers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, data in curves.items():
        ks = list(range(len(data["energies"])))
        ax1.plot(ks, data["energies"], marker="o", markersize=3, label=name)
        ax2.plot(ks, data["grad_rms"], marker="o", markersize=3, label=name)

    ax1.set_title("Variational Energy G(u_k)")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel("Energy G")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Gradient Norm ||∇G(u_k)||_RMS")
    ax2.set_xlabel("Iteration k")
    ax2.set_ylabel("Grad RMS")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
