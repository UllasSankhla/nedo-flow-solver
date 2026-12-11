"""NeDOFlowOptimizer: ~115K-parameter gradient-only learned iterative flow optimizer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .energy import VariationalFlowEnergy, build_image_pyramid, upsample_flow


class PixelLayerNorm(nn.Module):
    """Exact per-pixel LayerNorm over channel dim C on [B, C, H, W] without permutes."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class LocalAggBlock(nn.Module):
    """Lightweight NeDO-style local neighborhood aggregation + LayerNorm + 4x MLP block."""

    def __init__(self, dim: int, dilation: int = 1) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=dim,
            padding_mode="replicate",
        )
        self.pwconv = nn.Conv2d(dim, dim, kernel_size=1)
        self.norm1 = PixelLayerNorm(dim)
        self.norm2 = PixelLayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.pwconv(self.dwconv(x)))
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class OptimizationTrace:
    """Diagnostics captured across iterations."""

    flow: torch.Tensor
    energies: List[float]
    grad_rms: List[float]
    scales: List[float]
    step_flows: List[torch.Tensor]


class NeDOFlowOptimizer(nn.Module):
    """Neural Deformable Optimizer adapted to 2D optical flow grids (v3).

    Faithful to NeDO (Zhou et al., Dec 2026) with diagonal EMA preconditioning for fast motion:
      - Reads ONLY current gradient g_k, local per-pixel EMA-normalized gradient g_k/sqrt(v_k),
        and short history (h_his=3) of past global-RMS gradients and effective displacements
        (zero RGB channels).
      - Normalizes all gradients in the history window by the SAME current RMS norm r_k.
      - Normalizes past displacements by the previous iteration's global scale s_{k-1}.
      - Predicts per-pixel direction d_k and mean-pooled multiplicative log-scale l_k:
            s_k = s_{k-1} * exp(l_k),   delta_u_k = s_k * d_k
    """

    def __init__(
        self,
        hidden_dim: int = 48,
        h_his: int = 3,
        dilations: Tuple[int, ...] = (1, 2, 4, 8, 2, 1),
        max_log_scale_step: float = 1.2,
        use_grad_norm: bool = True,
        use_scale_head: bool = True,
        use_local_ema: bool = True,
        ema_beta: float = 0.7,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.h_his = h_his
        self.max_log_scale_step = max_log_scale_step
        self.use_grad_norm = use_grad_norm
        self.use_scale_head = use_scale_head
        self.use_local_ema = use_local_ema
        self.ema_beta = ema_beta

        # current g/r_k (2) + optional local EMA g/sqrt(v_k) (2) + past g (2*h) + past du (2*h)
        in_channels = 2 + (2 if use_local_ema else 0) + 4 * h_his

        # 2-layer MLP encoder (1x1 convs)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
        )

        # Multi-scale local aggregation processor blocks
        self.blocks = nn.ModuleList([LocalAggBlock(hidden_dim, dilation=d) for d in dilations])

        # Direction head: LayerNorm -> 2-layer MLP -> 2D direction
        self.dir_norm = PixelLayerNorm(hidden_dim)
        self.dir_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2, kernel_size=1),
        )

        # Scale head: global mean pool + 3 dimensionless optimization scalars
        # (has_hist, log_grad_ratio, grad_cosine) -> 2-layer MLP -> scalar log-scale l_k
        self.scale_head = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Learnable 3x3 depthwise residual skip on local preconditioned gradient (bounded in [-1, 1])
        # Gives small fast-moving foreground objects full reach while preventing early s_k collapse.
        self.skip_conv = nn.Conv2d(
            2, 2, kernel_size=3, padding=1, groups=2, bias=False, padding_mode="replicate"
        )
        nn.init.constant_(self.skip_conv.weight, -0.25 / 9.0)

        self._compiled_core = None
        self._init_output_heads()

    def compile_core(self, mode: str = "default") -> None:
        """JIT-compile the pure tensor backbone+heads with torch.compile for high-FPS inference."""
        self._compiled_core = torch.compile(self._forward_core, mode=mode)

    def _forward_core(
        self,
        f_k: torch.Tensor,
        scale_stats: torch.Tensor,
        s_prev: torch.Tensor,
        apply_scale: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        use_amp = f_k.is_cuda and f_k.dtype == torch.float32
        skip_src = f_k[:, 2:4] if self.use_local_ema else f_k[:, :2]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            v = self.encoder(f_k)
            for blk in self.blocks:
                v = blk(v)

            d_k = self.skip_conv(skip_src).float() + self.dir_head(self.dir_norm(v)).float()

            if apply_scale:
                v_pool = torch.cat([v.mean(dim=(2, 3)), scale_stats.to(v.dtype)], dim=1)  # [B, D+3]
                raw_l = self.scale_head(v_pool).float()  # [B, 1]
                l_k = self.max_log_scale_step * torch.tanh(raw_l / self.max_log_scale_step)
                s_k = (s_prev * torch.exp(l_k.view(-1, 1, 1, 1))).clamp(min=1e-3, max=15.0)
            else:
                s_k = s_prev

        return s_k * d_k, s_k

    def _init_output_heads(self) -> None:
        # Small initial step so early training never diverges off-image
        nn.init.normal_(self.dir_head[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.dir_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.zeros_(self.scale_head[-1].bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def build_input_features(
        self,
        g_k: torch.Tensor,
        g_hist: List[torch.Tensor],
        du_hist: List[torch.Tensor],
        s_prev: torch.Tensor,
        v_ema: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build scale-invariant input tensor, current RMS r_k, and updated per-pixel EMA v_k."""
        r_k = torch.sqrt((g_k * g_k).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        denom_g = r_k if self.use_grad_norm else torch.ones_like(r_k)
        denom_u = s_prev.clamp(min=1e-6) if self.use_scale_head else torch.ones_like(s_prev)

        g_sq = g_k * g_k
        if v_ema is None:
            v_k = g_sq
        else:
            v_k = self.ema_beta * v_ema + (1.0 - self.ema_beta) * g_sq

        feats = [(g_k / denom_g).clamp(-50.0, 50.0)]
        if self.use_local_ema:
            # Scale-invariant per-pixel diagonal preconditioner (Adam-like local normalization)
            g_local = g_k / (torch.sqrt(v_k) + 0.05 * r_k)
            feats.append(g_local.clamp(-5.0, 5.0))

        zeros = torch.zeros_like(g_k)
        for idx in range(self.h_his):
            if idx < len(g_hist):
                feats.append((g_hist[idx] / denom_g).clamp(-50.0, 50.0))
            else:
                feats.append(zeros)

        for idx in range(self.h_his):
            if idx < len(du_hist):
                feats.append((du_hist[idx] / denom_u).clamp(-50.0, 50.0))
            else:
                feats.append(zeros)

        return torch.cat(feats, dim=1), r_k, v_k

    def step(
        self,
        g_k: torch.Tensor,
        g_hist: List[torch.Tensor],
        du_hist: List[torch.Tensor],
        s_prev: torch.Tensor,
        v_ema: Optional[torch.Tensor] = None,
        freeze_scale: bool = False,
        skip_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one NeDO optimization step.

        Returns:
            delta_u: [B, 2, H, W] predicted flow update
            s_k:     [B, 1, 1, 1] updated global scale
            r_k:     [B, 1, 1, 1] current gradient RMS norm
            v_k:     [B, 2, H, W] updated per-pixel gradient-squared EMA
        """
        f_k, r_k, v_k = self.build_input_features(g_k, g_hist, du_hist, s_prev, v_ema=v_ema)

        # Dimensionless scale-invariant diagnostics for the global scale head
        b = g_k.shape[0]
        if len(g_hist) > 0:
            g_prev = g_hist[0]
            r_prev = torch.sqrt((g_prev * g_prev).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
            log_ratio = torch.log((r_k / r_prev).clamp(1e-3, 1e3)).view(b, 1)
            cos_align = ((g_k * g_prev).mean(dim=(1, 2, 3), keepdim=True) / (r_k * r_prev)).clamp(-1.0, 1.0).view(b, 1)
            has_hist = torch.ones((b, 1), device=g_k.device, dtype=g_k.dtype)
        else:
            log_ratio = torch.zeros((b, 1), device=g_k.device, dtype=g_k.dtype)
            cos_align = torch.zeros((b, 1), device=g_k.device, dtype=g_k.dtype)
            has_hist = torch.zeros((b, 1), device=g_k.device, dtype=g_k.dtype)
        scale_stats = torch.cat([has_hist, log_ratio, cos_align], dim=1)

        apply_scale = self.use_scale_head and not freeze_scale
        core_fn = self._compiled_core if self._compiled_core is not None else self._forward_core
        delta_u, s_k = core_fn(f_k, scale_stats, s_prev, apply_scale)
        return delta_u, s_k, r_k, v_k

    def solve_level(
        self,
        energy_fn: VariationalFlowEnergy,
        pair: Dict[str, torch.Tensor],
        u_init: torch.Tensor,
        num_iters: int = 5,
        lam_smooth: torch.Tensor | float | None = None,
        init_scale: float = 1.0,
        projection_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        record_trace: bool = False,
        freeze_scale: bool = False,
        skip_weight: float = 0.0,
    ) -> OptimizationTrace:
        """Run num_iters NeDO iterations on a single pyramid level."""
        b = u_init.shape[0]
        u = u_init.clone()
        s_prev = torch.full((b, 1, 1, 1), init_scale, device=u.device, dtype=u.dtype)
        g_hist: deque[torch.Tensor] = deque(maxlen=max(self.h_his, 1))
        du_hist: deque[torch.Tensor] = deque(maxlen=max(self.h_his, 1))
        v_ema: Optional[torch.Tensor] = None

        energies: List[float] = []
        grad_rms: List[float] = []
        scales: List[float] = []
        step_flows: List[torch.Tensor] = []

        if record_trace:
            e0, g0 = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
            energies.append(float(e0.mean().item()))
            grad_rms.append(float(torch.sqrt((g0 * g0).mean() + 1e-12).item()))
            scales.append(float(s_prev.mean().item()))
            step_flows.append(u.detach().clone())

        for _ in range(num_iters):
            _, g_k = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
            delta_u, s_k, _, v_k = self.step(
                g_k,
                list(g_hist),
                list(du_hist),
                s_prev,
                v_ema=v_ema,
                freeze_scale=freeze_scale,
                skip_weight=skip_weight,
            )

            if projection_fn is not None:
                u_next = projection_fn(u, delta_u)
            else:
                u_next = u + delta_u

            du_eff = (u_next - u).detach()
            u = u_next.detach()
            v_ema = v_k.detach()

            if self.h_his > 0:
                g_hist.appendleft(g_k.detach())
                du_hist.appendleft(du_eff)
            s_prev = s_k.detach()

            if record_trace:
                ek, gk = energy_fn.energy_and_grad(u, pair, lam_smooth=lam_smooth)
                energies.append(float(ek.mean().item()))
                grad_rms.append(float(torch.sqrt((gk * gk).mean() + 1e-12).item()))
                scales.append(float(s_k.mean().item()))
                step_flows.append(u.detach().clone())

        return OptimizationTrace(
            flow=u,
            energies=energies,
            grad_rms=grad_rms,
            scales=scales,
            step_flows=step_flows,
        )

    @torch.no_grad()
    def solve_pyramid(
        self,
        energy_fn: VariationalFlowEnergy,
        img0: torch.Tensor,
        img1: torch.Tensor,
        num_levels: int = 5,
        iters_per_level: int | Tuple[int, ...] = 5,
        lam_smooth: float | None = None,
        init_scale: float | Tuple[float, ...] = 1.0,
        projection_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        record_finest_trace: bool = False,
        freeze_scale: bool = False,
        skip_weight: float = 0.0,
    ) -> OptimizationTrace:
        """Coarse-to-fine multi-scale optical flow inference using shared NeDO weights.

        iters_per_level can be an int or a coarse-to-fine tuple of length num_levels
        (e.g., (10, 8, 8, 6, 4, 3) for fast-motion reach at low wall-clock cost).
        """
        pyr0 = build_image_pyramid(img0, num_levels=num_levels)
        pyr1 = build_image_pyramid(img1, num_levels=num_levels)

        if isinstance(iters_per_level, int):
            iter_sched = [iters_per_level] * num_levels
        else:
            assert len(iters_per_level) == num_levels
            iter_sched = list(iters_per_level)

        if isinstance(init_scale, (int, float)):
            scale_sched = [float(init_scale)] * num_levels
        else:
            assert len(init_scale) == num_levels
            scale_sched = [float(s) for s in init_scale]

        u: Optional[torch.Tensor] = None
        last_trace: Optional[OptimizationTrace] = None

        for idx_cf, lvl in enumerate(range(num_levels - 1, -1, -1)):
            i0, i1 = pyr0[lvl], pyr1[lvl]
            b, _, h, w = i0.shape
            if u is None:
                u = torch.zeros((b, 2, h, w), device=i0.device, dtype=i0.dtype)
            else:
                u = upsample_flow(u, (h, w))

            pair = energy_fn.prepare_pair(i0, i1)
            is_finest = lvl == 0
            trace = self.solve_level(
                energy_fn=energy_fn,
                pair=pair,
                u_init=u,
                num_iters=iter_sched[idx_cf],
                lam_smooth=lam_smooth,
                init_scale=scale_sched[idx_cf],
                projection_fn=projection_fn,
                record_trace=record_finest_trace and is_finest,
                freeze_scale=freeze_scale,
                skip_weight=skip_weight,
            )
            u = trace.flow
            last_trace = trace

        assert last_trace is not None
        return last_trace
