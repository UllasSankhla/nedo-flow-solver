"""NeDOVideoOptimizer v2: Flow-Aligned 3D Spatio-Temporal Mini-U-Net (~95K params) for video latents."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nedo_flow.energy import warp_image

from .latent_energy import LatentConstraintSpec, LatentVideoProximalEnergy


def _flow_aligned_temporal_agg(
    h: torch.Tensor,
    w_prev: torch.Tensor,
    w_curr: torch.Tensor,
    w_next: torch.Tensor,
    flow_lat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Flow-aligned 3-tap depthwise temporal aggregation over [B, C, T, H, W].

    When flow_lat [B, T-1, 2, Hf, Wf] is provided, warps frame t+1 backward to t via +flow_t
    and frame t-1 forward to t via -flow_{t-1} before mixing—eliminating cross-frame chroma
    smearing during fast motion.
    """
    b, c, t, ht, wt = h.shape
    if t == 1:
        return h * (w_prev + w_curr + w_next)

    if flow_lat is None:
        h_prev = torch.cat([h[:, :, :1], h[:, :, :-1]], dim=2)
        h_next = torch.cat([h[:, :, 1:], h[:, :, -1:]], dim=2)
        return h_prev * w_prev + h * w_curr + h_next * w_next

    # Resize flow_lat to match current feature map resolution (ht, wt)
    hf, wf = flow_lat.shape[-2], flow_lat.shape[-1]
    fl = flow_lat.reshape(b * (t - 1), 2, hf, wf).to(h.dtype)
    if hf != ht or wf != wt:
        fl = F.interpolate(fl, size=(ht, wt), mode="bilinear", align_corners=True)
        fl = torch.stack([fl[:, 0] * (wt / wf), fl[:, 1] * (ht / hf)], dim=1)

    # Warp t+1 -> t using +flow_t
    h_src_next = h[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(b * (t - 1), c, ht, wt)
    h_w_next = warp_image(h_src_next, fl).reshape(b, t - 1, c, ht, wt).permute(0, 2, 1, 3, 4)
    h_next = torch.cat([h_w_next, h[:, :, -1:]], dim=2)

    # Warp t-1 -> t using -flow_{t-1}
    h_src_prev = h[:, :, :-1].permute(0, 2, 1, 3, 4).reshape(b * (t - 1), c, ht, wt)
    h_w_prev = warp_image(h_src_prev, -fl).reshape(b, t - 1, c, ht, wt).permute(0, 2, 1, 3, 4)
    h_prev = torch.cat([h[:, :, :1], h_w_prev], dim=2)

    return h_prev * w_prev + h * w_curr + h_next * w_next


class _FlowAligned3DBlock(nn.Module):
    """Factorized 2D+1D residual block with flow-aligned temporal aggregation."""

    def __init__(self, dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, dim), dim)
        self.spatial = nn.Conv3d(
            dim, dim, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=dim, bias=False
        )
        # Learnable 3-tap depthwise temporal weights (prev, curr, next)
        self.t_prev = nn.Parameter(torch.full((1, dim, 1, 1, 1), 0.15))
        self.t_curr = nn.Parameter(torch.full((1, dim, 1, 1, 1), 0.70))
        self.t_next = nn.Parameter(torch.full((1, dim, 1, 1, 1), 0.15))

        self.pw1 = nn.Conv3d(dim, dim * 2, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv3d(dim * 2, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, flow_lat: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.act(self.norm1(x))
        hs = self.spatial(h)
        ht = _flow_aligned_temporal_agg(h, self.t_prev, self.t_curr, self.t_next, flow_lat=flow_lat)
        out = self.pw2(self.act(self.pw1(hs + ht)))
        return x + out


@dataclass
class LatentOptTrace:
    latent: torch.Tensor
    energies: List[float]
    grad_rms: List[float]
    scales: List[float]


class NeDOVideoOptimizer(nn.Module):
    """Flow-Aligned 3D Spatio-Temporal NeDO optimizer for Wan2.1 16-channel video latents.

    Supports full ablation flags (use_grad_norm, use_local_ema, use_scale_head, h_his)
    for publication-grade ablation benchmarks.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        dims: Tuple[int, int] = (48, 64),
        h_his: int = 3,
        max_log_scale_step: float = 0.8,
        ema_beta: float = 0.7,
        use_grad_norm: bool = True,
        use_local_ema: bool = True,
        use_scale_head: bool = True,
        use_flow_align: bool = True,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.dims = dims
        self.h_his = h_his
        self.max_log_scale_step = max_log_scale_step
        self.ema_beta = ema_beta
        self.use_grad_norm = use_grad_norm
        self.use_local_ema = use_local_ema
        self.use_scale_head = use_scale_head
        self.use_flow_align = use_flow_align

        c0, c1 = dims
        in_ch = latent_channels * ((2 if use_local_ema else 1) + 2 * h_his)

        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, c0, kernel_size=1),
            nn.SiLU(inplace=True),
        )
        self.enc0 = _FlowAligned3DBlock(c0, groups=8)

        self.down = nn.Conv3d(c0, c1, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.mid0 = _FlowAligned3DBlock(c1, groups=8)
        self.mid1 = _FlowAligned3DBlock(c1, groups=8)

        self.up_proj = nn.Conv3d(c1, c0, kernel_size=1)
        self.dec0 = _FlowAligned3DBlock(c0, groups=8)
        self.out_norm = nn.GroupNorm(min(8, c0), c0)

        self.dir_head = nn.Conv3d(c0, latent_channels, kernel_size=1)
        self.scale_head = nn.Conv3d(c0, 1, kernel_size=1)

        self.skip_scale = nn.Parameter(torch.full((1, latent_channels, 1, 1, 1), -0.35))
        nn.init.normal_(self.dir_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.dir_head.bias)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def build_input_features(
        self,
        g_k: torch.Tensor,
        g_hist: List[torch.Tensor],
        dz_hist: List[torch.Tensor],
        s_prev: torch.Tensor,
        v_ema: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_k = torch.sqrt((g_k * g_k).mean(dim=(1, 2, 3, 4), keepdim=True) + 1e-12)
        denom_g = r_k if self.use_grad_norm else torch.ones_like(r_k)
        g_sq = g_k * g_k
        v_k = g_sq if v_ema is None else (self.ema_beta * v_ema + (1.0 - self.ema_beta) * g_sq)
        denom_z = s_prev.clamp(min=1e-4) if self.use_scale_head else torch.ones_like(s_prev)

        feats = [(g_k / denom_g).clamp(-50.0, 50.0)]
        if self.use_local_ema:
            g_local = (g_k / (torch.sqrt(v_k) + 0.05 * r_k)).clamp(-5.0, 5.0)
            feats.append(g_local)

        zeros = torch.zeros_like(g_k)
        for idx in range(self.h_his):
            feats.append((g_hist[idx] / denom_g).clamp(-50.0, 50.0) if idx < len(g_hist) else zeros)
        for idx in range(self.h_his):
            feats.append((dz_hist[idx] / denom_z).clamp(-50.0, 50.0) if idx < len(dz_hist) else zeros)
        return torch.cat(feats, dim=1), r_k, v_k

    def step(
        self,
        g_k: torch.Tensor,
        g_hist: List[torch.Tensor],
        dz_hist: List[torch.Tensor],
        s_prev: torch.Tensor,
        v_ema: Optional[torch.Tensor] = None,
        flow_lat: Optional[torch.Tensor] = None,
        freeze_scale: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_k, r_k, v_k = self.build_input_features(g_k, g_hist, dz_hist, s_prev, v_ema=v_ema)
        _, _, t, h, w = f_k.shape
        pad_h = h % 2
        pad_w = w % 2
        x_in = F.pad(f_k, (0, pad_w, 0, pad_h, 0, 0), mode="replicate") if (pad_h or pad_w) else f_k

        fl_use = flow_lat if self.use_flow_align else None
        if fl_use is not None and (pad_h or pad_w):
            b_f, tm1, _, hf, wf = fl_use.shape
            fl_use = F.pad(fl_use.reshape(b_f * tm1, 2, hf, wf), (0, pad_w, 0, pad_h), mode="replicate").view(
                b_f, tm1, 2, hf + pad_h, wf + pad_w
            )

        apply_scale = self.use_scale_head and not freeze_scale
        use_amp = x_in.is_cuda and x_in.dtype == torch.float32
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e0 = self.enc0(self.stem(x_in), flow_lat=fl_use)
            m = self.mid1(self.mid0(self.down(e0), flow_lat=fl_use), flow_lat=fl_use)
            u0 = F.interpolate(
                self.up_proj(m), size=e0.shape[-3:], mode="trilinear", align_corners=False
            )
            feat = F.silu(self.out_norm(self.dec0(u0 + e0, flow_lat=fl_use)))
            d_net = self.dir_head(feat).float()
            raw_l = self.scale_head(feat).float() if apply_scale else None

        if pad_h or pad_w:
            d_net = d_net[:, :, :, :h, :w]
            if raw_l is not None:
                raw_l = raw_l[:, :, :, :h, :w]

        c = self.latent_channels
        skip_src = f_k[:, c : 2 * c] if self.use_local_ema else f_k[:, :c]
        d_k = self.skip_scale * skip_src + d_net

        if apply_scale and raw_l is not None:
            l_k = self.max_log_scale_step * torch.tanh(raw_l / self.max_log_scale_step)
            s_k = (s_prev * torch.exp(l_k)).clamp(min=1e-3, max=4.0)
        else:
            s_k = s_prev

        return s_k * d_k, s_k, r_k, v_k

    @torch.no_grad()
    def solve(
        self,
        energy_fn: LatentVideoProximalEnergy,
        spec: LatentConstraintSpec,
        z_init: Optional[torch.Tensor] = None,
        num_iters: int = 10,
        init_scale: float = 0.5,
        projection_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        record_trace: bool = False,
        freeze_scale: bool = False,
    ) -> LatentOptTrace:
        z = (spec.z_anchor if z_init is None else z_init).clone().float()
        b, _, t, h, w = z.shape
        s_prev = torch.full((b, 1, t, h, w), init_scale, device=z.device, dtype=z.dtype)
        g_hist: deque[torch.Tensor] = deque(maxlen=max(self.h_his, 1))
        dz_hist: deque[torch.Tensor] = deque(maxlen=max(self.h_his, 1))
        v_ema: Optional[torch.Tensor] = None

        energies: List[float] = []
        grad_rms: List[float] = []
        scales: List[float] = []

        if record_trace:
            e0, g0 = energy_fn.energy_and_grad(z, spec)
            energies.append(float(e0.mean().item()))
            grad_rms.append(float(torch.sqrt((g0 * g0).mean() + 1e-12).item()))
            scales.append(float(s_prev.mean().item()))

        for _ in range(num_iters):
            _, g_k = energy_fn.energy_and_grad(z, spec)
            dz, s_k, _, v_k = self.step(
                g_k,
                list(g_hist),
                list(dz_hist),
                s_prev,
                v_ema=v_ema,
                flow_lat=spec.flow_lat,
                freeze_scale=freeze_scale,
            )
            z_next = projection_fn(z, dz) if projection_fn is not None else (z + dz)
            dz_eff = (z_next - z).detach()
            z = z_next.detach()
            v_ema = v_k.detach()
            if self.h_his > 0:
                g_hist.appendleft(g_k.detach())
                dz_hist.appendleft(dz_eff)
            s_prev = s_k.detach()

            if record_trace:
                ek, gk = energy_fn.energy_and_grad(z, spec)
                energies.append(float(ek.mean().item()))
                grad_rms.append(float(torch.sqrt((gk * gk).mean() + 1e-12).item()))
                scales.append(float(s_k.mean().item()))

        return LatentOptTrace(latent=z, energies=energies, grad_rms=grad_rms, scales=scales)
