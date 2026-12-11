"""GPU procedural moving-texture & ground-truth optical flow generator."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from .energy import warp_image


def _multi_octave_texture(
    batch_size: int,
    h: int,
    w: int,
    device: torch.device,
    channels: int = 3,
) -> torch.Tensor:
    """Generate rich multi-scale textures (smooth shading + high-frequency edges/details)."""
    img = torch.zeros((batch_size, channels, h, w), device=device)
    octaves = [(8, 0.45), (16, 0.30), (32, 0.20), (64, 0.15), (128, 0.10)]
    total_w = 0.0
    for grid, weight in octaves:
        gh = max(min(grid, h), 4)
        gw = max(min(grid, w), 4)
        noise = torch.randn((batch_size, channels, gh, gw), device=device)
        up = F.interpolate(noise, size=(h, w), mode="bicubic", align_corners=False)
        img = img + weight * up
        total_w += weight

    # Add high-contrast sinusoidal / Gabor-like stripes for crisp spatial gradients
    ys = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xs = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
    freq = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(4.0, 14.0)
    theta = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.0, 3.14159)
    phase = torch.empty((batch_size, channels, 1, 1), device=device).uniform_(0.0, 6.28318)
    proj = xs * torch.cos(theta) + ys * torch.sin(theta)
    stripes = 0.22 * torch.sin(freq * proj + phase)

    img = img / total_w + stripes

    # Normalize each sample cleanly into [0.05, 0.95]
    lo = img.amin(dim=(1, 2, 3), keepdim=True)
    hi = img.amax(dim=(1, 2, 3), keepdim=True)
    img = 0.05 + 0.90 * (img - lo) / (hi - lo + 1e-6)
    return img.clamp(0.0, 1.0)


def _smooth_random_flow(
    batch_size: int,
    h: int,
    w: int,
    device: torch.device,
    max_disp: float = 12.0,
) -> torch.Tensor:
    """Generate smooth multi-scale motion fields (global affine + low-freq elastic deformation)."""
    ys = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1).expand(batch_size, 1, h, w)
    xs = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w).expand(batch_size, 1, h, w)

    # Global translation + mild rotation/scaling
    tx = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.5 * max_disp, 0.5 * max_disp)
    ty = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.5 * max_disp, 0.5 * max_disp)
    rot = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.08, 0.08)
    zoom = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.05, 0.05)

    ux_aff = tx + (zoom * xs - rot * ys) * (0.4 * w)
    uy_aff = ty + (rot * xs + zoom * ys) * (0.4 * h)

    # Smooth non-rigid component from coarse control grid
    coarse = torch.randn((batch_size, 2, 5, 5), device=device)
    elastic = F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=True)
    elastic = elastic / (elastic.abs().amax(dim=(1, 2, 3), keepdim=True) + 1e-6) * (0.45 * max_disp)

    flow = torch.cat([ux_aff, uy_aff], dim=1) + elastic
    # Keep max magnitude bounded near max_disp
    peak = flow.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = torch.minimum(torch.ones_like(peak), max_disp / peak)
    return flow * scale


def generate_synthetic_batch(
    batch_size: int = 8,
    h: int = 256,
    w: int = 256,
    max_disp: float = 12.0,
    with_moving_object: bool = True,
    noise_std: float = 0.005,
    illum_jitter: float = 0.04,
    device: torch.device | str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic (img0, img1, flow_gt) with exact backward-warp consistency.

    By construction:
        warp_image(img1, flow_gt) ~= img0   (exact up to occlusions, noise, illumination)
    """
    dev = torch.device(device)
    bg1 = _multi_octave_texture(batch_size, h, w, dev)
    bg_flow = _smooth_random_flow(batch_size, h, w, dev, max_disp=max_disp)
    bg0 = warp_image(bg1, bg_flow)

    if not with_moving_object:
        img0, img1, flow_gt = bg0, bg1, bg_flow
    else:
        # Composite 1–2 independently moving foreground objects with sharp motion boundaries
        fg1 = _multi_octave_texture(batch_size, h, w, dev)
        ys = torch.linspace(-1.0, 1.0, h, device=dev).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, 1, w)

        cx = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(-0.45, 0.45)
        cy = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(-0.45, 0.45)
        rx = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(0.18, 0.38)
        ry = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(0.18, 0.38)

        dist = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        # Soft-edged mask in frame 1 (1 pixel transition for clean antialiasing)
        mask1 = torch.sigmoid((1.0 - dist) * 18.0)

        fg_dx = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(-max_disp, max_disp)
        fg_dy = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(-max_disp, max_disp)
        fg_flow = torch.cat([fg_dx.expand(batch_size, 1, h, w), fg_dy.expand(batch_size, 1, h, w)], dim=1)

        mask0 = warp_image(mask1, fg_flow)
        fg0 = warp_image(fg1, fg_flow)

        img1 = mask1 * fg1 + (1.0 - mask1) * bg1
        img0 = mask0 * fg0 + (1.0 - mask0) * bg0
        hard_m0 = (mask0 > 0.5).to(bg_flow.dtype)
        flow_gt = hard_m0 * fg_flow + (1.0 - hard_m0) * bg_flow

    # Subtle brightness/contrast shift + sensor noise (realistic robustness test)
    if illum_jitter > 0.0:
        gain = 1.0 + torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(-illum_jitter, illum_jitter)
        bias = torch.empty((batch_size, 1, 1, 1), device=dev).uniform_(-illum_jitter * 0.5, illum_jitter * 0.5)
        img1 = (img1 * gain + bias).clamp(0.0, 1.0)
    if noise_std > 0.0:
        img0 = (img0 + torch.randn_like(img0) * noise_std).clamp(0.0, 1.0)
        img1 = (img1 + torch.randn_like(img1) * noise_std).clamp(0.0, 1.0)

    return img0, img1, flow_gt
