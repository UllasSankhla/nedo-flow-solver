"""Deep Perceptual Feature + Patch Gram Texture Loss (VGG-16) for Final-Step Perceptual Sharpening.

Replaces edge-selective hand-crafted Sobel/Laplacian filters with multi-layer frozen VGG-16
perceptual features (`relu1_2`, `relu2_2`, `relu3_3`, `relu4_3`), channel-normalized LPIPS-style
feature matching, local Patch Gram texture-correlation matching, and temporal perceptual consistency.

Targets fine micro-textures across the entire frame (fur strands, grass blades, foliage, water ripples,
fabric weave) rather than selectively accentuating high-contrast geometric edges.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16


class VGG16PerceptualTextureLoss(nn.Module):
    """Frozen VGG-16 Multi-Layer Perceptual + Patch Gram Texture + Temporal Consistency Loss.

    Expects `pred_rgb` and `tgt_rgb` of shape `[B, 3, T, H, W]` in `[-1, 1]`.
    """

    def __init__(self, device: str = "cuda:0", dtype: torch.dtype = torch.float32):
        super().__init__()
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        # Exact VGG-16 slice boundaries (after ReLU):
        # relu1_2 = 4, relu2_2 = 9, relu3_3 = 16, relu4_3 = 23
        self.slice1 = nn.Sequential(*list(feats[:4])).eval()
        self.slice2 = nn.Sequential(*list(feats[4:9])).eval()
        self.slice3 = nn.Sequential(*list(feats[9:16])).eval()
        self.slice4 = nn.Sequential(*list(feats[16:23])).eval()
        for p in self.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device=device, dtype=dtype)

    def _extract(self, x_m11: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x01 = (x_m11.float() + 1.0) * 0.5
        xn = (x01 - self.mean) / self.std
        f1 = self.slice1(xn)
        f2 = self.slice2(f1)
        f3 = self.slice3(f2)
        f4 = self.slice4(f3)
        return f1, f2, f3, f4

    @staticmethod
    def _unit_norm(f: torch.Tensor) -> torch.Tensor:
        return f / (torch.sqrt((f * f).sum(dim=1, keepdim=True) + 1e-8))

    @staticmethod
    def _patch_gram_loss(fp: torch.Tensor, fg: torch.Tensor, grid: int = 4) -> torch.Tensor:
        """Local Patch Gram matrix loss: matches fine texture correlations inside each spatial tile."""
        N, C, H, W = fp.shape
        gh = min(grid, max(1, H // 4))
        gw = min(grid, max(1, W // 4))
        ph, pw = H // gh, W // gw
        if ph < 2 or pw < 2:
            gh, gw, ph, pw = 1, 1, H, W
        fp_c = fp[:, :, : gh * ph, : gw * pw]
        fg_c = fg[:, :, : gh * ph, : gw * pw]
        # Reshape into [N * gh * gw, C, ph * pw]
        p_tiles = fp_c.view(N, C, gh, ph, gw, pw).permute(0, 2, 4, 1, 3, 5).reshape(-1, C, ph * pw)
        g_tiles = fg_c.view(N, C, gh, ph, gw, pw).permute(0, 2, 4, 1, 3, 5).reshape(-1, C, ph * pw)
        # Unit-normalize channels per pixel so Gram captures pure texture covariance
        p_tiles = p_tiles / (torch.sqrt((p_tiles * p_tiles).sum(dim=1, keepdim=True) + 1e-8))
        g_tiles = g_tiles / (torch.sqrt((g_tiles * g_tiles).sum(dim=1, keepdim=True) + 1e-8))
        norm_hw = float(ph * pw)
        # Scale by C so Gram off-diagonals have O(1) variance (unit-normed channels have entry ~ 1/C)
        gp = (torch.bmm(p_tiles, p_tiles.transpose(1, 2)) / norm_hw) * float(C)
        gg = (torch.bmm(g_tiles, g_tiles.transpose(1, 2)) / norm_hw) * float(C)
        return F.l1_loss(gp, gg)

    def forward(self, pred_rgb: torch.Tensor, tgt_rgb: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, C, T, H, W = pred_rgb.shape
        dev = self.mean.device
        p = pred_rgb.to(dev).permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W).float()
        g = tgt_rgb.to(dev).permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W).float()

        # 1. Light Charbonnier color/luminance anchor
        l_charb = torch.sqrt((p - g).pow(2) + 1e-6).mean()

        # 2. Multi-layer LPIPS-style unit-normalized VGG-16 perceptual feature loss
        p1, p2, p3, p4 = self._extract(p)
        with torch.no_grad():
            g1, g2, g3, g4 = self._extract(g)

        # Multiply unit-normed L1 by sqrt(C) so all 4 layers have balanced O(0.5) scale (just like LPIPS!)
        layer_weights = (0.35, 1.0, 1.15, 0.85)
        l_perc = torch.tensor(0.0, device=dev)
        l_var = torch.tensor(0.0, device=dev)
        for w, fp, fg in zip(layer_weights, (p1, p2, p3, p4), (g1, g2, g3, g4)):
            ch_scale = float(fp.shape[1]) ** 0.5
            l_perc = l_perc + w * ch_scale * F.l1_loss(self._unit_norm(fp), self._unit_norm(fg))
            # Relative anti-blur texture-activation variance preservation (normalized -> O(0.05), never dominates!)
            fg_std = fg.std(dim=(2, 3))
            fp_std = fp.std(dim=(2, 3))
            l_var = l_var + w * F.relu((fg_std - fp_std) / (fg_std + 1e-4)).mean()

        # 3. Local Patch Gram / Style Texture Loss on relu2_2 (fine fur/grass/grain) & relu3_3 (mid-scale textures)
        l_gram = 1.0 * self._patch_gram_loss(p2, g2, grid=4) + 0.8 * self._patch_gram_loss(p3, g3, grid=2)

        # 4. Temporal perceptual feature consistency on relu2_2 (zero micro-texture shimmer!)
        if T > 1:
            ch_s2 = float(p2.shape[1]) ** 0.5
            p2_v = self._unit_norm(p2).view(B, T, p2.shape[1], p2.shape[2], p2.shape[3])
            g2_v = self._unit_norm(g2).view(B, T, g2.shape[1], g2.shape[2], g2.shape[3])
            l_temp = ch_s2 * F.l1_loss(p2_v[:, 1:] - p2_v[:, :-1], g2_v[:, 1:] - g2_v[:, :-1])
        else:
            l_temp = torch.tensor(0.0, device=dev)

        total = 0.12 * l_charb + 0.65 * l_perc + 0.55 * l_gram + 0.35 * l_var + 0.25 * l_temp
        return total, {
            "vgg_perc": float(l_perc.item()),
            "vgg_gram": float(l_gram.item()),
            "vgg_var": float(l_var.item()),
            "charb": float(l_charb.item()),
        }
