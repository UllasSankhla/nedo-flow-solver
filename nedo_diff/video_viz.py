"""Visual helpers for NeDO-Diff: side-by-side video filmstrips and animated GIFs for the gallery."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def video_tensor_to_uint8(vid: torch.Tensor) -> np.ndarray:
    """Convert [T, 3, H, W] or [3, T, H, W] tensor in [0, 1] -> [T, H, W, 3] uint8."""
    v = vid.detach().cpu().float()
    if v.ndim == 5:
        v = v[0]
    if v.shape[0] == 3 and v.shape[1] != 3:
        v = v.permute(1, 2, 3, 0)
    else:
        v = v.permute(0, 2, 3, 1)
    return (v.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)


def save_video_comparison_strip(
    videos: Dict[str, np.ndarray],
    out_path: str | Path,
    num_frames: int = 6,
    title: str = "NeDO-Diff Video Comparison",
) -> None:
    """Save a multi-row filmstrip PNG with crisp horizontal headers above each row."""
    names = list(videos.keys())
    nrows = len(names)
    t_total = min(v.shape[0] for v in videos.values())
    idxs = np.linspace(0, t_total - 1, min(num_frames, t_total)).round().astype(int)
    ncols = len(idxs)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.1 * ncols, 2.45 * nrows + 0.7),
        gridspec_kw={"hspace": 0.34, "wspace": 0.05},
    )
    if nrows == 1:
        axes = axes[None, :]
    if ncols == 1:
        axes = axes[:, None]

    for r, name in enumerate(names):
        frames = videos[name]
        # Crisp horizontal label spanning above the row (never vertical/overlapping!)
        axes[r, 0].text(
            0.0,
            1.05,
            name,
            transform=axes[r, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color="#111827",
        )
        for c, fi in enumerate(idxs):
            axes[r, c].imshow(frames[fi])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].text(
                    0.97,
                    0.05,
                    f"Frame {fi}",
                    transform=axes[r, c].transAxes,
                    ha="right",
                    va="bottom",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.65, edgecolor="none"),
                )

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.02)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor="white")
    plt.close(fig)


def save_side_by_side_gif(
    videos: Dict[str, np.ndarray],
    out_path: str | Path,
    fps: int = 8,
) -> None:
    """Save horizontal side-by-side animated GIF (automatically displayed in gallery!)."""
    names = list(videos.keys())
    t_total = min(v.shape[0] for v in videos.values())
    gif_frames: List[np.ndarray] = []

    for t in range(t_total):
        panels = []
        for name in names:
            frame = videos[name][t]
            # Add a slim dark header strip with method label
            h, w, _ = frame.shape
            bar = np.full((24, w, 3), 20, dtype=np.uint8)
            panels.append(np.vstack([bar, frame]))
        combined = np.hstack(panels)
        gif_frames.append(combined)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), gif_frames, fps=fps, loop=0)
