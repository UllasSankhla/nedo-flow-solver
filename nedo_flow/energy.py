"""Variational optical flow energy G(u), image warping, pyramids, and Jacobian."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier(sq_val: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Smooth Charbonnier penalty sqrt(x^2 + eps^2) - eps (vanishes at 0)."""
    return torch.sqrt(sq_val + eps * eps) - eps


_BASE_GRID_CACHE: dict = {}


def make_base_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached pixel coordinate grid [1, 2, H, W] with (x, y) in [0..W-1], [0..H-1]."""
    key = (h, w, device, dtype)
    grid = _BASE_GRID_CACHE.get(key)
    if grid is None:
        ys = torch.arange(h, device=device, dtype=dtype)
        xs = torch.arange(w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0)
        _BASE_GRID_CACHE[key] = grid
    return grid


def warp_image(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward-warp img [B, C, H, W] using pixel-unit flow [B, 2, H, W] (ux, uy).

    Computes out(x, y) = img(x + ux(x, y), y + uy(x, y)).
    """
    _, _, h, w = img.shape
    base = make_base_grid(h, w, img.device, img.dtype)
    coords = base + flow  # [B, 2, H, W]

    gx = 2.0 * coords[:, 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * coords[:, 1] / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)  # [B, H, W, 2]

    return F.grid_sample(
        img,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def image_spatial_gradients(img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Central finite-difference spatial gradients (dx, dy) for [B, C, H, W]."""
    pad_x = F.pad(img, (1, 1, 0, 0), mode="replicate")
    dx = 0.5 * (pad_x[:, :, :, 2:] - pad_x[:, :, :, :-2])

    pad_y = F.pad(img, (0, 0, 1, 1), mode="replicate")
    dy = 0.5 * (pad_y[:, :, 2:, :] - pad_y[:, :, :-2, :])
    return dx, dy


def flow_forward_differences(flow: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward differences (du/dx, du/dy) of shape [B, 2, H, W] with zero boundary diff."""
    du_dx = F.pad(flow[:, :, :, 1:] - flow[:, :, :, :-1], (0, 1, 0, 0))
    du_dy = F.pad(flow[:, :, 1:, :] - flow[:, :, :-1, :], (0, 0, 0, 1))
    return du_dx, du_dy


def compute_flow_jacobian_det(flow: torch.Tensor) -> torch.Tensor:
    """Compute discrete warp Jacobian determinant det(I + grad u) [B, 1, H-1, W-1].

    Values <= 0 indicate warp fold-overs / pixel inversions.
    """
    du_dx = flow[:, :, :-1, 1:] - flow[:, :, :-1, :-1]  # [B, 2, H-1, W-1]
    du_dy = flow[:, :, 1:, :-1] - flow[:, :, :-1, :-1]  # [B, 2, H-1, W-1]
    det = (1.0 + du_dx[:, 0]) * (1.0 + du_dy[:, 1]) - du_dy[:, 0] * du_dx[:, 1]
    return det.unsqueeze(1)


def _gaussian_blur_2d(img: torch.Tensor, sigma: float = 0.8) -> torch.Tensor:
    """Separable 5-tap Gaussian blur for anti-aliased pyramid downsampling."""
    if sigma <= 0:
        return img
    coords = torch.arange(-2, 3, device=img.device, dtype=img.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    c = img.shape[1]
    kx = k1d.view(1, 1, 1, 5).expand(c, 1, 1, 5)
    ky = k1d.view(1, 1, 5, 1).expand(c, 1, 5, 1)
    out = F.conv2d(F.pad(img, (2, 2, 0, 0), mode="reflect"), kx, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, 2, 2), mode="reflect"), ky, groups=c)
    return out


def build_image_pyramid(
    img: torch.Tensor,
    num_levels: int = 4,
    blur_sigma: float = 0.8,
) -> List[torch.Tensor]:
    """Build fine-to-coarse image pyramid [level_0 (full), ..., level_{L-1} (coarsest)]."""
    pyr = [img]
    cur = img
    for _ in range(1, num_levels):
        _, _, h, w = cur.shape
        nh, nw = max(h // 2, 8), max(w // 2, 8)
        blurred = _gaussian_blur_2d(cur, sigma=blur_sigma)
        cur = F.interpolate(blurred, size=(nh, nw), mode="bilinear", align_corners=False)
        pyr.append(cur)
    return pyr


def upsample_flow(flow: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Bilinearly upsample flow to target_hw and rescale displacement magnitudes."""
    _, _, h, w = flow.shape
    th, tw = target_hw
    up = F.interpolate(flow, size=(th, tw), mode="bilinear", align_corners=True)
    scale_x = (tw - 1) / max(w - 1, 1)
    scale_y = (th - 1) / max(h - 1, 1)
    return torch.stack([up[:, 0] * scale_x, up[:, 1] * scale_y], dim=1)


class VariationalFlowEnergy(nn.Module):
    """Differentiable variational optical flow energy G(u):

        G(u) = E_photo(u) + alpha * E_grad(u) + lambda * E_smooth(u)

    Returns per-sample scalar energy [B] normalized by spatial pixels so that
    loss magnitudes are invariant to image resolution.
    """

    def __init__(
        self,
        lam_smooth: float = 0.1,
        alpha_grad: float = 0.5,
        eps_data: float = 1e-3,
        eps_smooth: float = 1e-3,
    ) -> None:
        super().__init__()
        self.lam_smooth = lam_smooth
        self.alpha_grad = alpha_grad
        self.eps_data = eps_data
        self.eps_smooth = eps_smooth

    def prepare_pair(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
    ) -> dict:
        """Precompute spatial image gradients once per pyramid level."""
        cache = {"img0": img0, "img1": img1}
        if self.alpha_grad > 0.0:
            dx0, dy0 = image_spatial_gradients(img0)
            dx1, dy1 = image_spatial_gradients(img1)
            cache["grad0"] = torch.cat([dx0, dy0], dim=1)
            cache["grad1"] = torch.cat([dx1, dy1], dim=1)
        return cache

    def forward(
        self,
        flow: torch.Tensor,
        pair: dict,
        lam_smooth: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Evaluate per-sample scalar energy G(flow) of shape [B]."""
        img0 = pair["img0"]
        img1 = pair["img1"]
        lam = self.lam_smooth if lam_smooth is None else lam_smooth

        warped1 = warp_image(img1, flow)
        diff = warped1 - img0
        e_photo = charbonnier(diff * diff, eps=self.eps_data).mean(dim=(1, 2, 3))

        if self.alpha_grad > 0.0:
            w_grad1 = warp_image(pair["grad1"], flow)
            g_diff = w_grad1 - pair["grad0"]
            e_grad = charbonnier(g_diff * g_diff, eps=self.eps_data).mean(dim=(1, 2, 3))
        else:
            e_grad = torch.zeros_like(e_photo)

        du_dx, du_dy = flow_forward_differences(flow)
        grad_sq = (du_dx * du_dx + du_dy * du_dy).sum(dim=1)  # [B, H, W]
        e_smooth = charbonnier(grad_sq, eps=self.eps_smooth).mean(dim=(1, 2))

        if isinstance(lam, torch.Tensor):
            lam = lam.view(-1).to(e_photo.device, e_photo.dtype)
        return e_photo + self.alpha_grad * e_grad + lam * e_smooth

    def energy_and_grad(
        self,
        flow: torch.Tensor,
        pair: dict,
        lam_smooth: torch.Tensor | float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute detached (G(flow) [B], per-pixel gradient d(H*W*G)/dflow [B, 2, H, W]).

        Scaling by H*W makes the local gradient resolution-invariant (O(1e-2) at every
        pyramid level from 32x32 to 4K) so RMS normalization never underflows.
        """
        _, _, h, w = flow.shape
        with torch.enable_grad():
            u = flow.detach().requires_grad_(True)
            energy = self.forward(u, pair, lam_smooth=lam_smooth)
            grad = torch.autograd.grad((energy * (h * w)).sum(), u, create_graph=False)[0]
        return energy.detach(), grad.detach()
