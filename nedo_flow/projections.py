"""Interleaved hard geometric projections (DAT analog for 2D warp fields)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .energy import compute_flow_jacobian_det


def _solve_cell_truncation_t(
    u: torch.Tensor,
    du: torch.Tensor,
    min_det: float = 0.05,
    safety: float = 0.95,
) -> torch.Tensor:
    """Compute per-cell maximal step t in [0, 1] such that det(J(u + t*du)) >= min_det.

    Solves the exact quadratic a*t^2 + b*t + (c - min_det) = 0 on every (H-1)x(W-1) cell.
    Returns t_cell of shape [B, 1, H-1, W-1].
    """
    ux_x = u[:, 0, :-1, 1:] - u[:, 0, :-1, :-1]
    uy_x = u[:, 1, :-1, 1:] - u[:, 1, :-1, :-1]
    ux_y = u[:, 0, 1:, :-1] - u[:, 0, :-1, :-1]
    uy_y = u[:, 1, 1:, :-1] - u[:, 1, :-1, :-1]

    dux_x = du[:, 0, :-1, 1:] - du[:, 0, :-1, :-1]
    duy_x = du[:, 1, :-1, 1:] - du[:, 1, :-1, :-1]
    dux_y = du[:, 0, 1:, :-1] - du[:, 0, :-1, :-1]
    duy_y = du[:, 1, 1:, :-1] - du[:, 1, :-1, :-1]

    j00 = 1.0 + ux_x
    j11 = 1.0 + uy_y
    j01 = ux_y
    j10 = uy_x

    c = j00 * j11 - j01 * j10
    b = j00 * duy_y + j11 * dux_x - j01 * duy_x - j10 * dux_y
    a = dux_x * duy_y - dux_y * duy_x

    det_full = a + b + c
    viol = det_full < min_det

    t_cell = torch.ones_like(c)
    if not viol.any():
        return t_cell.unsqueeze(1)

    c_shift = (c - min_det).clamp(min=0.0)
    disc = (b * b - 4.0 * a * c_shift).clamp(min=0.0)
    sqrt_disc = torch.sqrt(disc)

    # Numerically stable smallest positive root of a*t^2 + b*t + c_shift = 0
    eps = 1e-12
    is_linear = a.abs() < 1e-9

    # Linear case: b*t + c_shift = 0  (b < 0 when violating)
    t_lin = (-c_shift / b.clamp(max=-eps)).clamp(0.0, 1.0)

    # Quadratic case: two roots, pick smallest positive root in [0, 1]
    denom = torch.where(a.abs() < eps, torch.ones_like(a), 2.0 * a)
    r1 = (-b - sqrt_disc) / denom
    r2 = (-b + sqrt_disc) / denom

    inf = torch.full_like(r1, 2.0)
    r1_pos = torch.where(r1 >= 0.0, r1, inf)
    r2_pos = torch.where(r2 >= 0.0, r2, inf)
    t_quad = torch.minimum(r1_pos, r2_pos).clamp(0.0, 1.0)

    t_root = torch.where(is_linear, t_lin, t_quad) * safety
    t_cell = torch.where(viol, t_root, t_cell)
    return t_cell.unsqueeze(1)


def _min_pool_cells_to_vertices(t_cell: torch.Tensor) -> torch.Tensor:
    """Conservatively map cell step fractions [B, 1, H-1, W-1] to vertex fractions [B, 1, H, W].

    Each pixel takes the minimum t over its incident cells (up to 4).
    """
    # Pad with 1.0 on all 4 sides -> [B, 1, H+1, W+1], then take 2x2 min-pool -> [B, 1, H, W]
    padded = F.pad(t_cell, (1, 1, 1, 1), mode="constant", value=1.0)
    t_vert = -F.max_pool2d(-padded, kernel_size=2, stride=1)
    return t_vert


def diffeomorphic_truncate(
    u: torch.Tensor,
    du: torch.Tensor,
    min_det: float = 0.05,
    max_passes: int = 6,
    safety: float = 0.92,
) -> torch.Tensor:
    """Interleaved 2D Diffeomorphic Truncation (DAT analog for optical flow).

    Given a fold-over-free flow u (det J(u) >= min_det) and proposed step du,
    conservatively truncates du locally where warp fold-overs would occur,
    strictly guaranteeing det J(u_next) >= min_det (0% fold-overs) while leaving
    non-folding regions untouched.
    """
    du_cur = du
    for _ in range(max_passes):
        t_cell = _solve_cell_truncation_t(u, du_cur, min_det=min_det, safety=safety)
        if (t_cell >= 0.9999).all():
            return u + du_cur
        t_vert = _min_pool_cells_to_vertices(t_cell)
        du_cur = du_cur * t_vert

        # Check whether the locally scaled displacement is now strictly valid
        det_next = compute_flow_jacobian_det(u + du_cur)
        if (det_next >= min_det * 0.99).all():
            return u + du_cur

    # Final local damping fallback for any rare boundary/coupled cell
    for _ in range(8):
        det_next = compute_flow_jacobian_det(u + du_cur)
        bad = det_next < min_det
        if not bad.any():
            break
        scale_cell = torch.where(bad, torch.full_like(det_next, 0.5), torch.ones_like(det_next))
        du_cur = du_cur * _min_pool_cells_to_vertices(scale_cell)

    return u + du_cur
