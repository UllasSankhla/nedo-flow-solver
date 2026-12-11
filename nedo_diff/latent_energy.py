"""Explicit static scalar proximal energy G_t(z) and hard projections for 3D video latents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nedo_flow.energy import warp_image


@dataclass
class LatentConstraintSpec:
    """Specification of a fixed-t proximal guidance problem over Wan2.1 3D latents [B, C, T, H, W].

    Supports zero-shot composition of:
      1. Generative prior anchor:  0.5 * w_prior * ||z - z_anchor||^2
      2. Masked observation / keyframe / inpainting fidelity: 0.5 * lam_mask * ||M * (z - z_obs)||^2
      3. Spatial downsampling / blur observation: 0.5 * lam_blur * ||A(z) - y_low||^2
      4. Temporal smoothness / motion-warped consistency: lam_temp * E_temp(z; flow_lat)
    """

    z_anchor: torch.Tensor                        # [B, C, T, H, W] denoised estimate from frozen DiT
    w_prior: torch.Tensor | float = 1.0           # 1 / sigma_t^2 (analog of cloth inertia 1 / h^2)
    mask: Optional[torch.Tensor] = None           # [B, 1, T, H, W] in [0, 1], 1 = observed/known
    z_obs: Optional[torch.Tensor] = None          # [B, C, T, H, W] target observed latent
    lam_mask: torch.Tensor | float = 0.0          # penalty weight for masked observation
    y_down: Optional[torch.Tensor] = None         # [B, C, T, H//s, W//s] low-res latent observation
    down_factor: int = 2
    lam_down: torch.Tensor | float = 0.0
    flow_lat: Optional[torch.Tensor] = None       # [B, T-1, 2, H, W] latent-grid flow (t -> t+1)
    lam_temp: torch.Tensor | float = 0.0          # temporal consistency weight
    lam_spatial: torch.Tensor | float = 0.0       # spatial smoothness / seam-healing weight
    coarse_warp_pool: int = 2                     # low-pass pool before warping so fine textures stay sharp!
    clamp_range: Tuple[float, float] = (-6.0, 6.0)


def _charbonnier(sq: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    return torch.sqrt(sq + eps * eps) - eps


def _as_batch_weight(val: torch.Tensor | float, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.view(-1).to(ref.device, ref.dtype)
    return torch.full((ref.shape[0],), float(val), device=ref.device, dtype=ref.dtype)


class LatentVideoProximalEnergy(nn.Module):
    """Differentiable scalar energy G_t(z) for inner-loop video diffusion guidance.

    Returns per-sample scalar energy [B] normalized by total elements (C*T*H*W),
    and provides resolution-invariant per-voxel gradients d(C*T*H*W*G)/dz.
    """

    def __init__(self, eps_temp: float = 1e-2) -> None:
        super().__init__()
        self.eps_temp = eps_temp

    def forward(self, z: torch.Tensor, spec: LatentConstraintSpec) -> torch.Tensor:
        # 1) Generative prior anchor (quadratic, strongly convex — exact analog of cloth inertia)
        w_p = _as_batch_weight(spec.w_prior, z)
        diff_p = z - spec.z_anchor
        e_prior = 0.5 * w_p * (diff_p * diff_p).mean(dim=(1, 2, 3, 4))
        total = e_prior

        # 2) Masked latent observation (video inpainting / outpainting / keyframe bridging)
        if spec.mask is not None and spec.z_obs is not None:
            lam_m = _as_batch_weight(spec.lam_mask, z)
            if (lam_m > 0).any():
                diff_m = (z - spec.z_obs) * spec.mask
                denom = spec.mask.mean(dim=(1, 2, 3, 4)).clamp(min=1e-4)
                e_mask = 0.5 * lam_m * (diff_m * diff_m).mean(dim=(1, 2, 3, 4)) / denom
                total = total + e_mask

        # 3) Spatial downsampling / blur fidelity (latent video super-resolution)
        if spec.y_down is not None:
            lam_d = _as_batch_weight(spec.lam_down, z)
            if (lam_d > 0).any():
                b, c, t, h, w = z.shape
                z_2d = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
                z_low = F.avg_pool2d(z_2d, kernel_size=spec.down_factor, stride=spec.down_factor)
                z_low = z_low.reshape(b, t, c, z_low.shape[-2], z_low.shape[-1]).permute(0, 2, 1, 3, 4)
                diff_d = z_low - spec.y_down
                e_down = 0.5 * lam_d * (diff_d * diff_d).mean(dim=(1, 2, 3, 4))
                total = total + e_down

        # 4) Temporal consistency (either direct temporal smoothness or coarse-frequency NeDO-Flow warping)
        lam_t = _as_batch_weight(spec.lam_temp, z)
        if (lam_t > 0).any() and z.shape[2] > 1:
            if spec.flow_lat is not None:
                # Apply warping on spatially low-pass pooled latents when coarse_warp_pool > 1
                # so motion guidance locks coarse trajectories without blurring fine Wan2.1 textures!
                b, c, t, h, w = z.shape
                p = max(int(spec.coarse_warp_pool), 1)
                if p > 1 and h >= 2 * p and w >= 2 * p:
                    z_2d = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
                    z_lp = F.avg_pool2d(z_2d, kernel_size=p, stride=p)
                    hl, wl = z_lp.shape[-2], z_lp.shape[-1]
                    z_lp = z_lp.reshape(b, t, c, hl, wl).permute(0, 2, 1, 3, 4)

                    fl_flat = spec.flow_lat.reshape(b * (t - 1), 2, h, w)
                    fl_lp = F.interpolate(fl_flat, size=(hl, wl), mode="bilinear", align_corners=True)
                    fl_lp = torch.stack([fl_lp[:, 0] * (wl / w), fl_lp[:, 1] * (hl / h)], dim=1)

                    z_next = z_lp[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(b * (t - 1), c, hl, wl)
                    z_warped = warp_image(z_next, fl_lp).reshape(b, t - 1, c, hl, wl).permute(0, 2, 1, 3, 4)
                    dt = z_warped - z_lp[:, :, :-1]
                else:
                    z_next = z[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(b * (t - 1), c, h, w)
                    fl = spec.flow_lat.reshape(b * (t - 1), 2, h, w)
                    z_warped = warp_image(z_next, fl).reshape(b, t - 1, c, h, w).permute(0, 2, 1, 3, 4)
                    dt = z_warped - z[:, :, :-1]
            else:
                dt = z[:, :, 1:] - z[:, :, :-1]
            e_temp = lam_t * _charbonnier(dt * dt, eps=self.eps_temp).mean(dim=(1, 2, 3, 4))
            total = total + e_temp

        # 5) Spatial boundary seam continuity (heals mask borders without flattening interiors)
        lam_s = _as_batch_weight(spec.lam_spatial, z)
        if (lam_s > 0).any():
            dx = z[:, :, :, :, 1:] - z[:, :, :, :, :-1]
            dy = z[:, :, :, 1:, :] - z[:, :, :, :-1, :]
            if spec.mask is not None:
                # Focus spatial continuity on a 2-voxel seam band around the mask boundary
                m = spec.mask
                dil = F.max_pool3d(m, kernel_size=(1, 5, 5), stride=1, padding=(0, 2, 2))
                ero = -F.max_pool3d(-m, kernel_size=(1, 5, 5), stride=1, padding=(0, 2, 2))
                seam = (dil - ero).clamp(0.0, 1.0)
                sx = torch.maximum(seam[:, :, :, :, 1:], seam[:, :, :, :, :-1])
                sy = torch.maximum(seam[:, :, :, 1:, :], seam[:, :, :, :-1, :])
                denom_x = sx.mean(dim=(1, 2, 3, 4)).clamp(min=1e-4)
                denom_y = sy.mean(dim=(1, 2, 3, 4)).clamp(min=1e-4)
                e_sp = 0.5 * (
                    (_charbonnier(dx * dx, eps=self.eps_temp) * sx).mean(dim=(1, 2, 3, 4)) / denom_x
                    + (_charbonnier(dy * dy, eps=self.eps_temp) * sy).mean(dim=(1, 2, 3, 4)) / denom_y
                )
            else:
                e_sp = 0.5 * (
                    _charbonnier(dx * dx, eps=self.eps_temp).mean(dim=(1, 2, 3, 4))
                    + _charbonnier(dy * dy, eps=self.eps_temp).mean(dim=(1, 2, 3, 4))
                )
            total = total + lam_s * e_sp

        return total

    def energy_and_grad(
        self, z: torch.Tensor, spec: LatentConstraintSpec
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute detached (G_t(z) [B], per-voxel gradient d(N*G_t)/dz [B, C, T, H, W])."""
        n_vox = float(z.shape[1] * z.shape[2] * z.shape[3] * z.shape[4])
        with torch.enable_grad():
            z_req = z.detach().requires_grad_(True)
            e = self.forward(z_req, spec)
            g = torch.autograd.grad((e * n_vox).sum(), z_req, create_graph=False)[0]
        return e.detach(), g.detach()


def hard_project_latent(
    z: torch.Tensor,
    dz: torch.Tensor,
    spec: LatentConstraintSpec,
    enforce_mask: bool = True,
) -> torch.Tensor:
    """Interleaved hard projection T(z + dz) (DAT analog for video diffusion latents).

    Enforces exact known-region / keyframe constraints and valid latent bounds between
    NeDO iterations so subsequent steps smoothly heal boundaries around projected voxels.
    """
    z_next = (z + dz).clamp(spec.clamp_range[0], spec.clamp_range[1])
    if enforce_mask and spec.mask is not None and spec.z_obs is not None:
        # Exact projection on hard-observed voxels (mask == 1.0)
        z_next = spec.mask * spec.z_obs + (1.0 - spec.mask) * z_next
    return z_next
