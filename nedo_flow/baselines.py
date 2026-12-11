"""Classical energy-matched optical flow baselines (GD, Adam, L-BFGS, Farneback)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch

from .energy import VariationalFlowEnergy, build_image_pyramid, upsample_flow


@dataclass
class BaselineResult:
    name: str
    flow: torch.Tensor
    energies: List[float]
    grad_rms: List[float]
    elapsed_ms: float


def solve_level_adam(
    energy_fn: VariationalFlowEnergy,
    pair: Dict[str, torch.Tensor],
    u_init: torch.Tensor,
    num_iters: int = 50,
    lr: float = 0.25,
    lam_smooth: float | None = None,
    projection_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    record_trace: bool = False,
) -> BaselineResult:
    u = u_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)

    energies: List[float] = []
    grad_rms: List[float] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if record_trace:
        e0, g0 = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
        energies.append(float(e0.mean().item()))
        grad_rms.append(float(torch.sqrt((g0 * g0).mean() + 1e-12).item()))

    for _ in range(num_iters):
        u_prev = u.detach().clone()
        opt.zero_grad()
        loss = energy_fn(u, pair, lam_smooth=lam_smooth).sum()
        loss.backward()
        opt.step()

        if projection_fn is not None:
            with torch.no_grad():
                u.copy_(projection_fn(u_prev, u.detach() - u_prev))

        if record_trace:
            ek, gk = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
            energies.append(float(ek.mean().item()))
            grad_rms.append(float(torch.sqrt((gk * gk).mean() + 1e-12).item()))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BaselineResult(
        name=f"Adam({num_iters}, lr={lr})",
        flow=u.detach(),
        energies=energies,
        grad_rms=grad_rms,
        elapsed_ms=elapsed_ms,
    )


def solve_level_lbfgs(
    energy_fn: VariationalFlowEnergy,
    pair: Dict[str, torch.Tensor],
    u_init: torch.Tensor,
    num_iters: int = 30,
    lr: float = 1.0,
    lam_smooth: float | None = None,
    record_trace: bool = False,
) -> BaselineResult:
    u = u_init.clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [u],
        lr=lr,
        max_iter=1,
        history_size=10,
        line_search_fn="strong_wolfe",
    )

    energies: List[float] = []
    grad_rms: List[float] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if record_trace:
        e0, g0 = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
        energies.append(float(e0.mean().item()))
        grad_rms.append(float(torch.sqrt((g0 * g0).mean() + 1e-12).item()))

    for _ in range(num_iters):
        def closure():
            opt.zero_grad()
            loss = energy_fn(u, pair, lam_smooth=lam_smooth).sum()
            loss.backward()
            return loss

        opt.step(closure)
        if record_trace:
            ek, gk = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
            energies.append(float(ek.mean().item()))
            grad_rms.append(float(torch.sqrt((gk * gk).mean() + 1e-12).item()))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BaselineResult(
        name=f"L-BFGS({num_iters})",
        flow=u.detach(),
        energies=energies,
        grad_rms=grad_rms,
        elapsed_ms=elapsed_ms,
    )


def solve_pyramid_classical(
    method: str,
    energy_fn: VariationalFlowEnergy,
    img0: torch.Tensor,
    img1: torch.Tensor,
    num_levels: int = 4,
    iters_per_level: int = 40,
    lam_smooth: float | None = None,
    lr: float | None = None,
    projection_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    record_finest_trace: bool = False,
) -> BaselineResult:
    """Coarse-to-fine Adam or L-BFGS solver on the exact same variational energy."""
    pyr0 = build_image_pyramid(img0, num_levels=num_levels)
    pyr1 = build_image_pyramid(img1, num_levels=num_levels)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    u: Optional[torch.Tensor] = None
    last_res: Optional[BaselineResult] = None

    for lvl in range(num_levels - 1, -1, -1):
        i0, i1 = pyr0[lvl], pyr1[lvl]
        b, _, h, w = i0.shape
        if u is None:
            u = torch.zeros((b, 2, h, w), device=i0.device, dtype=i0.dtype)
        else:
            u = upsample_flow(u, (h, w))

        pair = energy_fn.prepare_pair(i0, i1)
        is_finest = lvl == 0
        if method == "adam":
            res = solve_level_adam(
                energy_fn,
                pair,
                u,
                num_iters=iters_per_level,
                lr=0.25 if lr is None else lr,
                lam_smooth=lam_smooth,
                projection_fn=projection_fn,
                record_trace=record_finest_trace and is_finest,
            )
        elif method == "lbfgs":
            res = solve_level_lbfgs(
                energy_fn,
                pair,
                u,
                num_iters=iters_per_level,
                lr=1.0 if lr is None else lr,
                lam_smooth=lam_smooth,
                record_trace=record_finest_trace and is_finest,
            )
        else:
            raise ValueError(f"Unknown classical method: {method}")
        u = res.flow
        last_res = res

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    assert last_res is not None
    return BaselineResult(
        name=last_res.name,
        flow=last_res.flow,
        energies=last_res.energies,
        grad_rms=last_res.grad_rms,
        elapsed_ms=total_ms,
    )


def solve_farneback(img0: torch.Tensor, img1: torch.Tensor) -> BaselineResult:
    """OpenCV Farneback optical flow baseline (CPU) for [B, C, H, W] in [0, 1]."""
    t0 = time.perf_counter()
    flows = []
    b = img0.shape[0]
    for i in range(b):
        g0 = (img0[i].detach().cpu().permute(1, 2, 0).numpy().mean(axis=-1) * 255.0).astype(np.uint8)
        g1 = (img1[i].detach().cpu().permute(1, 2, 0).numpy().mean(axis=-1) * 255.0).astype(np.uint8)
        f = cv2.calcOpticalFlowFarneback(
            g0,
            g1,
            None,
            pyr_scale=0.5,
            levels=4,
            winsize=15,
            iterations=5,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        flows.append(torch.from_numpy(f).permute(2, 0, 1))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    flow = torch.stack(flows, dim=0).to(img0.device, img0.dtype)
    return BaselineResult(name="Farneback(CPU)", flow=flow, energies=[], grad_rms=[], elapsed_ms=elapsed_ms)
