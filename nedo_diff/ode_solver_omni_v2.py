"""NeDO-Solver v2 for MiniMax-H3 Omni (24-ch Video + 32-ch Stereo Audio, 1-NFE INT8 ConvRot).

Adapts all 5 Neural Deformable Optimizer (Zhou et al., Dec 2026) principles to MiniMax-H3:
  1. Regime-Split High-Capacity Video Solvers (Solver_Hi for sigma_v >= 0.923, Solver_Lo for sigma_v < 0.923):
     At shift=12.0, sigma_v = 12/13 ~= 0.923 is the exact midpoint of 30/10/8/6/4-step schedules!
     Splitting doubles effective video capacity (~7.8M video params + ~1.2M audio params = ~9.1M total)
     at ~3-5 ms/step in BF16, while allowing Stage-4 VGG-16 perceptual sharpening to refine ONLY
     Solver_Lo + InnerRefiner without perturbing global motion layout!
  2. Mode-Aware 1-Bit FL2VA I2V vs. T2VA Conditioning (`is_i2v` FiLM + Frame-0 Keyframe Mask Channel):
     Eliminates the v1 T2VA->I2V domain-shift regression so one unified checkpoint excels at BOTH
     FL2VA I2V and T2VA!
  3. Full h_his=3 Shared-RMS Velocity & Scale-Normalized Effective Displacement History (Learned L-BFGS)
     for BOTH Video (24-ch 5D) and Stereo Audio (32-ch 1D) with 4-level factorized 3D ConvNeXt (4x-MLP),
     Bottleneck 3D FlashAttention, 3-level 1D Audio ConvNeXt + 1D Attention, and NeDO's global
     mean-pooled multiplicative log-scale s_k = s_{k-1} * exp(l_k).
  4. Co-Optimized Coupled Video+Audio Non-Uniform Sigma Schedules (`sched_8`, `sched_6`, `sched_4`)
     initialized at MiniMax-H3's native (shift_v=12.0, shift_a=3.0) curves (0 extra NFEs!).
  5. Interleaved Interior-Exact Safeguards + Effective Displacement Feedback (DAT analog) AND
     24-ch NeDO Inner-Loop Final Variational Refiner (K=4 analytical steps, 0 DiT calls).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ode_solver import make_minimax_h3_sigmas
from .ode_solver_v2 import (
    BottleneckAttn3D,
    ChannelLayerNorm3d,
    ConvNeXtFiLM3DBlock,
    NeDOLatentInnerRefiner,
    SolverHistoryV2,
)


MINIMAX_SIGMA_SPLIT = 12.0 / 13.0  # 0.9230769... exact midpoint of shift=12.0


# ==============================================================================
# 1. 1D CONVNEXT & ATTENTION BUILDING BLOCKS FOR STEREO AUDIO BRANCH
# ==============================================================================

class ChannelLayerNorm1d(nn.Module):
    """Channels-first LayerNorm for [B, C, L] audio latent tensors."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)


class ConvNeXtFiLM1DBlock(nn.Module):
    """1D ConvNeXt block with LayerNorm, FiLM conditioning, and 4x-expanded MLP for audio latents."""

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        expand: int = 4,
        kernel_size: int = 5,
        layer_scale_init: float = 0.15,
    ):
        super().__init__()
        self.dw = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels)
        self.norm = ChannelLayerNorm1d(channels)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        hidden = channels * expand
        self.pw1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.pw2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.gamma_res = nn.Parameter(torch.full((1, channels, 1), layer_scale_init))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma.view(x.shape[0], -1, 1)) + beta.view(x.shape[0], -1, 1)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + self.gamma_res * h


class BottleneckAttn1D(nn.Module):
    """Full-sequence 1D Multi-Head Self-Attention at the coarsest audio U-Net bottleneck."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = ChannelLayerNorm1d(channels)
        self.pos_proj = nn.Linear(1, channels)
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        h = self.norm(x).transpose(1, 2)  # [B, L, C]
        pos = torch.linspace(-1.0, 1.0, L, device=x.device, dtype=x.dtype).view(1, L, 1)
        h = h + self.pos_proj(pos)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, L, C)
        out = self.proj(out).transpose(1, 2)
        return x + out


# ==============================================================================
# 2. COUPLED MONOTONIC LEARNED SIGMA SCHEDULES (VIDEO shift=12 + AUDIO shift=3)
# ==============================================================================

class LearnedMonotonicSchedule(nn.Module):
    """Differentiable strictly decreasing sigma schedule from 1.0 -> 0.0 (N steps, N+1 endpoints)."""

    def __init__(self, num_steps: int, shift: float, min_gap: float = 0.004):
        super().__init__()
        self.num_steps = int(num_steps)
        self.shift = float(shift)
        self.min_gap = float(min_gap)

        init_s, _ = make_minimax_h3_sigmas(num_steps + 1, shift=shift)
        gaps = (init_s[:-1] - init_s[1:]).clamp(min=1e-4)
        slack = max(1.0 - self.num_steps * self.min_gap, 1e-4)
        p_init = ((gaps - self.min_gap) / slack).clamp(min=1e-4)
        self.logits = nn.Parameter(torch.log(p_init / p_init.sum()))

    def get_sigmas(self) -> torch.Tensor:
        p = F.softmax(self.logits, dim=0)
        slack = max(1.0 - self.num_steps * self.min_gap, 1e-4)
        gaps = self.min_gap + slack * p
        # Build strictly decreasing [1.0, ..., 0.0]
        cum = torch.cumsum(gaps, dim=0)
        interior = (1.0 - cum[:-1]).clamp(1e-4, 1.0 - 1e-4)
        one = interior.new_ones(1)
        zero = interior.new_zeros(1)
        return torch.cat([one, interior, zero], dim=0)


class LearnedOmniSigmaSchedule(nn.Module):
    """Coupled Video (shift=12) + Audio (shift=3) learned schedules for a given step budget N."""

    def __init__(self, num_steps: int, shift_v: float = 12.0, shift_a: float = 3.0):
        super().__init__()
        self.num_steps = int(num_steps)
        self.video = LearnedMonotonicSchedule(num_steps, shift=shift_v, min_gap=0.004)
        self.audio = LearnedMonotonicSchedule(num_steps, shift=shift_a, min_gap=0.010)

    def get_sigmas(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.video.get_sigmas(), self.audio.get_sigmas()


# ==============================================================================
# 3. MODE-AWARE 24-CH VIDEO SOLVER BRANCH (Solver_Hi / Solver_Lo)
# ==============================================================================

class NeDOH3VideoBranchV2(nn.Module):
    """High-capacity (~3.9M param) 24-ch video NeDO-Solver v2 branch for MiniMax-H3 (1-NFE, v_sign=+1).

    Differences vs. Wan2.2-A14B branch:
      - 24-ch input latents, velocity_sign = +1.0 (data-ward velocity)
      - 1-NFE CFG-distilled: no wasted v_delta channel -> 8*24 + 1(f0_mask) = 193 stem channels
      - Explicit 1-bit `is_i2v` flag in FiLM + Frame-0 keyframe indicator channel for FL2VA I2V!
    """

    def __init__(
        self,
        latent_channels: int = 24,
        c0: int = 80,
        c1: int = 128,
        c2: int = 192,
        c3: int = 224,
        cond_dim: int = 96,
        num_attn_heads: int = 4,
        use_regime_gate: bool = True,
        drop_path: float = 0.05,
        velocity_sign: float = 1.0,
        eps_rms: float = 1e-4,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.use_regime_gate = use_regime_gate
        self.velocity_sign = float(velocity_sign)
        self.eps_rms = eps_rms

        # Step features (13): [sigma, sigma_next, h, log_h, log(h/h1), log(h/h2),
        #                      has_h1, has_h2, has_h3, mid_arch, is_low_regime, regime_switched, is_i2v]
        cond_in_dim = 13
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Part 1: Per-channel 3rd-order multistep + momentum + exp drift (5 * C, no CFG delta needed)
        self.multistep_head = nn.Linear(cond_dim, 5 * latent_channels)
        nn.init.zeros_(self.multistep_head.weight)
        nn.init.zeros_(self.multistep_head.bias)

        # 1-bit regime-switch soft-reset gate (4 * C: dv1, dv2, dv3, dmom)
        if use_regime_gate:
            self.regime_gate_head = nn.Linear(cond_dim, 4 * latent_channels)
            nn.init.zeros_(self.regime_gate_head.weight)
            nn.init.constant_(self.regime_gate_head.bias, -1.5)  # sigmoid(-1.5) ~= 0.18 initial carry
        else:
            self.regime_gate_head = None

        # Part 2: Full h_his=3 L-BFGS input stem (8*C + 1 = 193 channels for C=24):
        # [v_tilde, v1_tilde, v2_tilde, v3_tilde, dz1_tilde, dz2_tilde, dz3_tilde, z0_tilde, f0_i2v_mask]
        in_ch = 8 * latent_channels + 1
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, c0, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            ChannelLayerNorm3d(c0),
            nn.SiLU(),
            nn.Conv3d(c0, c0, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
        )

        # 4-Level Factorized 3D ConvNeXt (4x-MLP) Encoder
        self.enc0a = ConvNeXtFiLM3DBlock(c0, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.25)
        self.enc0b = ConvNeXtFiLM3DBlock(c0, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.5)

        self.down1 = nn.Conv3d(c0, c1, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.enc1a = ConvNeXtFiLM3DBlock(c1, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.5)
        self.enc1b = ConvNeXtFiLM3DBlock(c1, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.75)

        self.down2 = nn.Conv3d(c1, c2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.enc2 = ConvNeXtFiLM3DBlock(c2, cond_dim, expand=4, spatial_kernel=3, drop_path=drop_path)

        self.down3 = nn.Conv3d(c2, c3, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.bot1 = ConvNeXtFiLM3DBlock(c3, cond_dim, expand=4, spatial_kernel=3, drop_path=drop_path)
        self.bot_attn = BottleneckAttn3D(c3, num_heads=num_attn_heads, cond_dim=cond_dim)
        self.bot2 = ConvNeXtFiLM3DBlock(c3, cond_dim, expand=4, spatial_kernel=3, drop_path=drop_path)

        # Original NeDO Global Mean-Pooled Multiplicative Scale Head: s_k = s_{k-1} * exp(l_k)
        self.global_scale_mlp = nn.Sequential(
            nn.Linear(c3 + cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 1),
        )
        nn.init.zeros_(self.global_scale_mlp[-1].weight)
        nn.init.zeros_(self.global_scale_mlp[-1].bias)

        # 4-Level Decoder with skip fusions
        self.up2_proj = nn.Conv3d(c3 + c2, c2, kernel_size=1)
        self.dec2 = ConvNeXtFiLM3DBlock(c2, cond_dim, expand=4, spatial_kernel=3, drop_path=drop_path * 0.75)

        self.up1_proj = nn.Conv3d(c2 + c1, c1, kernel_size=1)
        self.dec1a = ConvNeXtFiLM3DBlock(c1, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.5)
        self.dec1b = ConvNeXtFiLM3DBlock(c1, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.5)

        self.up0_proj = nn.Conv3d(c1 + c0, c0, kernel_size=1)
        self.dec0a = ConvNeXtFiLM3DBlock(c0, cond_dim, expand=4, spatial_kernel=5, drop_path=drop_path * 0.25)
        self.dec0b = ConvNeXtFiLM3DBlock(c0, cond_dim, expand=4, spatial_kernel=5, drop_path=0.0)

        self.out_norm = ChannelLayerNorm3d(c0)
        self.dir_head = nn.Conv3d(c0, latent_channels, kernel_size=1)
        nn.init.zeros_(self.dir_head.weight)
        nn.init.zeros_(self.dir_head.bias)

        self.local_scale_head = nn.Conv3d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.local_scale_head.weight)
        nn.init.zeros_(self.local_scale_head.bias)

        self.hf_guard_logit = nn.Parameter(torch.zeros(1, latent_channels, 1, 1, 1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_step(
        self,
        z_t: torch.Tensor,
        v_pred: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        is_i2v: float | torch.Tensor = 1.0,
        v_hist: Optional[list[torch.Tensor]] = None,
        veff_hist: Optional[list[torch.Tensor]] = None,
        h_hist: Optional[list[float]] = None,
        rid_hist: Optional[list[int]] = None,
        scale_global_prev: Optional[torch.Tensor] = None,
        regime_id: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one video NeDO-Solver v2 step with exact Euler zero-init & interior-exact safeguard.

        Returns:
            z_next:        Post-safeguard next video latent [B, 24, T, H, W]
            v_eff_actual:  Actual effective post-projection velocity = (z_next - z_t) / (sign * h_k)
            scale_global:  Updated global NeDO multiplicative scale [B, 1, 1, 1, 1]
        """
        B, C, T, H, W = z_t.shape
        device, dtype = z_t.device, z_t.dtype

        v_hist = v_hist or []
        veff_hist = veff_hist or []
        h_hist = h_hist or []
        rid_hist = rid_hist or []

        has_h1 = torch.full((B,), 1.0 if len(v_hist) >= 1 else 0.0, device=device, dtype=dtype)
        has_h2 = torch.full((B,), 1.0 if len(v_hist) >= 2 else 0.0, device=device, dtype=dtype)
        has_h3 = torch.full((B,), 1.0 if len(v_hist) >= 3 else 0.0, device=device, dtype=dtype)

        v1 = v_hist[0] if len(v_hist) >= 1 else v_pred
        v2 = v_hist[1] if len(v_hist) >= 2 else v1
        v3 = v_hist[2] if len(v_hist) >= 3 else v2

        veff1 = veff_hist[0] if len(veff_hist) >= 1 else v1
        veff2 = veff_hist[1] if len(veff_hist) >= 2 else veff1
        veff3 = veff_hist[2] if len(veff_hist) >= 3 else veff2

        sigma_b = sigma.to(device=device, dtype=dtype).view(B)
        sigma_n = sigma_next.to(device=device, dtype=dtype).view(B)
        h_k = (sigma_b - sigma_n).clamp(min=1e-5)

        h1_val = float(h_hist[0]) if len(h_hist) >= 1 else float(h_k[0].item())
        h2_val = float(h_hist[1]) if len(h_hist) >= 2 else h1_val
        h1_b = torch.full((B,), max(h1_val, 1e-5), device=device, dtype=dtype)
        h2_b = torch.full((B,), max(h2_val, 1e-5), device=device, dtype=dtype)

        if regime_id is None:
            rid_b = (sigma_b < MINIMAX_SIGMA_SPLIT).to(dtype=dtype)
        else:
            rid_b = regime_id.to(device=device, dtype=dtype).view(B)

        if len(rid_hist) >= 1:
            prev_rid = torch.full((B,), float(rid_hist[0]), device=device, dtype=dtype)
            reg_switched = (rid_b - prev_rid).abs().clamp(0.0, 1.0)
        else:
            reg_switched = torch.zeros(B, device=device, dtype=dtype)

        if isinstance(is_i2v, torch.Tensor):
            i2v_b = is_i2v.to(device=device, dtype=dtype).view(B)
        else:
            i2v_b = torch.full((B,), float(is_i2v), device=device, dtype=dtype)

        if scale_global_prev is None:
            s_glob_prev = torch.ones((B, 1, 1, 1, 1), device=device, dtype=dtype)
        else:
            s_glob_prev = scale_global_prev.to(device=device, dtype=dtype).view(B, 1, 1, 1, 1)

        mid_arch = 4.0 * sigma_b * (1.0 - sigma_b)
        step_feats = torch.stack(
            [
                sigma_b,
                sigma_n,
                h_k,
                torch.log(h_k + 1e-4) * 0.25,
                torch.log((h_k + 1e-4) / (h1_b + 1e-4)).clamp(-2.0, 2.0) * 0.5,
                torch.log((h_k + 1e-4) / (h2_b + 1e-4)).clamp(-2.0, 2.0) * 0.5,
                has_h1,
                has_h2,
                has_h3,
                mid_arch,
                rid_b,
                reg_switched,
                i2v_b,
            ],
            dim=-1,
        )
        cond = self.cond_mlp(step_feats)

        # ---- Part 1: Step-Aware Per-Channel 3rd-Order Multistep + Momentum + Drift ----
        raw_ms = self.multistep_head(cond).view(B, 5, C, 1, 1, 1)
        c_ab1 = 0.65 * torch.tanh(raw_ms[:, 0]) * has_h1.view(B, 1, 1, 1, 1)
        c_ab2 = 0.45 * torch.tanh(raw_ms[:, 1]) * has_h2.view(B, 1, 1, 1, 1)
        c_ab3 = 0.30 * torch.tanh(raw_ms[:, 2]) * has_h3.view(B, 1, 1, 1, 1)
        c_mom = 0.55 * torch.tanh(raw_ms[:, 3]) * has_h1.view(B, 1, 1, 1, 1)
        c_exp = 0.25 * torch.tanh(raw_ms[:, 4])

        dv1 = v_pred - v1
        dv2 = v1 - v2
        dv3 = v2 - v3
        dmom = veff1 - v_pred

        if self.use_regime_gate and self.regime_gate_head is not None:
            gates = torch.sigmoid(self.regime_gate_head(cond)).view(B, 4, C, 1, 1, 1)
            sw = reg_switched.view(B, 1, 1, 1, 1)
            dv1 = dv1 * (1.0 - sw + sw * gates[:, 0])
            dv2 = dv2 * (1.0 - sw + sw * gates[:, 1])
            dv3 = dv3 * (1.0 - sw + sw * gates[:, 2])
            dmom = dmom * (1.0 - sw + sw * gates[:, 3])

        v_ms = (
            v_pred
            + c_ab1 * dv1
            + c_ab2 * dv2
            + c_ab3 * dv3
            + c_mom * dmom
            + c_exp * z_t
        )

        # ---- Part 2: Full h_his=3 Shared-RMS L-BFGS History + Frame-0 I2V Mask ----
        rms_v = torch.sqrt(v_pred.float().pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2).to(dtype)
        inv_rms = 1.0 / rms_v
        inv_disp = 1.0 / (rms_v * s_glob_prev.clamp(min=0.25))

        v_t = v_pred * inv_rms
        v1_t = (v1 * inv_rms) * has_h1.view(B, 1, 1, 1, 1)
        v2_t = (v2 * inv_rms) * has_h2.view(B, 1, 1, 1, 1)
        v3_t = (v3 * inv_rms) * has_h3.view(B, 1, 1, 1, 1)

        dz1_t = (veff1 * inv_disp) * has_h1.view(B, 1, 1, 1, 1)
        dz2_t = (veff2 * inv_disp) * has_h2.view(B, 1, 1, 1, 1)
        dz3_t = (veff3 * inv_disp) * has_h3.view(B, 1, 1, 1, 1)

        # Projected clean-frame estimate: for v_sign=+1, x0_hat = z_t + sigma * v_pred
        z0_est = z_t + self.velocity_sign * sigma_b.view(B, 1, 1, 1, 1) * v_pred
        z0_rms = torch.sqrt(z0_est.float().pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2).to(dtype)
        z0_t = z0_est / z0_rms

        # Explicit Frame-0 keyframe indicator channel (1 at t=0 when is_i2v=1, else 0)
        f0_mask = torch.zeros((B, 1, T, H, W), device=device, dtype=dtype)
        f0_mask[:, :, 0] = i2v_b.view(B, 1, 1, 1)

        x_in = torch.cat([v_t, v1_t, v2_t, v3_t, dz1_t, dz2_t, dz3_t, z0_t, f0_mask], dim=1)

        # 4-level Factorized 3D ConvNeXt U-Net + Bottleneck 3D FlashAttention
        e0 = self.enc0b(self.enc0a(self.stem(x_in), cond), cond)
        e1 = self.enc1b(self.enc1a(self.down1(e0), cond), cond)
        e2 = self.enc2(self.down2(e1), cond)
        b = self.bot1(self.down3(e2), cond)
        b = self.bot_attn(b, cond)
        b = self.bot2(b, cond)

        # Original NeDO Global Mean-Pooled Multiplicative Scale: s_k = s_{k-1} * exp(l_k)
        b_pool = b.mean(dim=(2, 3, 4))
        log_ds = 0.45 * torch.tanh(self.global_scale_mlp(torch.cat([b_pool, cond], dim=-1)))
        s_glob_new = (s_glob_prev * torch.exp(log_ds.view(B, 1, 1, 1, 1))).clamp(0.40, 2.20)

        # Decoder with exact size alignment (works for any odd/even H, W!)
        u2 = F.interpolate(b, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(self.up2_proj(torch.cat([u2, e2], dim=1)), cond)

        u1 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1b(self.dec1a(self.up1_proj(torch.cat([u1, e1], dim=1)), cond), cond)

        u0 = F.interpolate(d1, size=e0.shape[2:], mode="trilinear", align_corners=False)
        d0 = self.dec0b(self.dec0a(self.up0_proj(torch.cat([u0, e0], dim=1)), cond), cond)
        d0 = self.out_norm(d0)

        d_raw = self.dir_head(d0) * rms_v
        local_scale = torch.exp(0.35 * torch.tanh(self.local_scale_head(d0)))
        v_eff_pre = s_glob_new * local_scale * v_ms + d_raw

        # Gentle learnable high-frequency detail residual (strictly zero at init!)
        hf_gain = 0.15 * torch.tanh(self.hf_guard_logit)
        z_next_raw = z_t + self.velocity_sign * h_k.view(B, 1, 1, 1, 1) * v_eff_pre
        z_blur = F.avg_pool3d(z_next_raw, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        z_next = z_next_raw + hf_gain * (z_next_raw - z_blur)

        # Interior-exact safeguard (untouched inside |z| <= 7*std -> exact 0.0 Euler at init!)
        z_std = z_t.float().std(dim=(1, 2, 3, 4), keepdim=True).clamp(min=0.5).to(dtype)
        lim = 7.0 * z_std
        excess = z_next.abs() - lim
        z_clamped = z_next.sign() * (lim + z_std * torch.tanh(excess.clamp(min=0.0) / z_std))
        z_next = torch.where(excess > 0.0, z_clamped, z_next)

        v_eff_actual = (z_next - z_t) / (self.velocity_sign * h_k.view(B, 1, 1, 1, 1))
        return z_next, v_eff_actual, s_glob_new


# ==============================================================================
# 4. 32-CH STEREO AUDIO SOLVER BRANCH (1D ConvNeXt + 1D Attention + h_his=3)
# ==============================================================================

class NeDOH3AudioBranchV2(nn.Module):
    """High-capacity (~1.2M param) 1D ConvNeXt stereo audio NeDO-Solver v2 branch (32-ch, v_sign=+1)."""

    def __init__(
        self,
        latent_channels: int = 32,
        c0: int = 96,
        c1: int = 144,
        c2: int = 192,
        cond_dim: int = 64,
        num_attn_heads: int = 4,
        velocity_sign: float = 1.0,
        eps_rms: float = 1e-4,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.velocity_sign = float(velocity_sign)
        self.eps_rms = eps_rms

        # Step features (12): [sigma_a, sigma_a_next, h_a, log_ha, log(ha/ha1), log(ha/ha2),
        #                      has_h1, has_h2, has_h3, sigma_v, h_v, is_i2v]
        self.cond_mlp = nn.Sequential(
            nn.Linear(12, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        self.multistep_head = nn.Linear(cond_dim, 5 * latent_channels)
        nn.init.zeros_(self.multistep_head.weight)
        nn.init.zeros_(self.multistep_head.bias)

        # Full h_his=3 L-BFGS input stem (8 * 32 = 256 ch)
        in_ch = 8 * latent_channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, c0, kernel_size=3, padding=1),
            ChannelLayerNorm1d(c0),
            nn.SiLU(),
        )

        self.enc0 = ConvNeXtFiLM1DBlock(c0, cond_dim, expand=4, kernel_size=5)
        self.down1 = nn.Conv1d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.enc1 = ConvNeXtFiLM1DBlock(c1, cond_dim, expand=4, kernel_size=5)
        self.down2 = nn.Conv1d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.bot1 = ConvNeXtFiLM1DBlock(c2, cond_dim, expand=4, kernel_size=3)
        self.bot_attn = BottleneckAttn1D(c2, num_heads=num_attn_heads)
        self.bot2 = ConvNeXtFiLM1DBlock(c2, cond_dim, expand=4, kernel_size=3)

        self.global_scale_mlp = nn.Sequential(
            nn.Linear(c2 + cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 1),
        )
        nn.init.zeros_(self.global_scale_mlp[-1].weight)
        nn.init.zeros_(self.global_scale_mlp[-1].bias)

        self.up1_proj = nn.Conv1d(c2 + c1, c1, kernel_size=1)
        self.dec1 = ConvNeXtFiLM1DBlock(c1, cond_dim, expand=4, kernel_size=5)
        self.up0_proj = nn.Conv1d(c1 + c0, c0, kernel_size=1)
        self.dec0 = ConvNeXtFiLM1DBlock(c0, cond_dim, expand=4, kernel_size=5)

        self.out_norm = ChannelLayerNorm1d(c0)
        self.dir_head = nn.Conv1d(c0, latent_channels, kernel_size=1)
        nn.init.zeros_(self.dir_head.weight)
        nn.init.zeros_(self.dir_head.bias)

        self.local_scale_head = nn.Conv1d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.local_scale_head.weight)
        nn.init.zeros_(self.local_scale_head.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_step(
        self,
        z_t: torch.Tensor,         # [B*2, 32, L]
        v_pred: torch.Tensor,      # [B*2, 32, L]
        sigma: torch.Tensor,       # [B*2]
        sigma_next: torch.Tensor,  # [B*2]
        sigma_vid: torch.Tensor,   # [B*2]
        h_vid: torch.Tensor,       # [B*2]
        is_i2v: float | torch.Tensor = 1.0,
        v_hist: Optional[list[torch.Tensor]] = None,
        veff_hist: Optional[list[torch.Tensor]] = None,
        h_hist: Optional[list[float]] = None,
        scale_global_prev: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, L = z_t.shape
        device, dtype = z_t.device, z_t.dtype

        v_hist = v_hist or []
        veff_hist = veff_hist or []
        h_hist = h_hist or []

        has_h1 = torch.full((B,), 1.0 if len(v_hist) >= 1 else 0.0, device=device, dtype=dtype)
        has_h2 = torch.full((B,), 1.0 if len(v_hist) >= 2 else 0.0, device=device, dtype=dtype)
        has_h3 = torch.full((B,), 1.0 if len(v_hist) >= 3 else 0.0, device=device, dtype=dtype)

        v1 = v_hist[0] if len(v_hist) >= 1 else v_pred
        v2 = v_hist[1] if len(v_hist) >= 2 else v1
        v3 = v_hist[2] if len(v_hist) >= 3 else v2

        veff1 = veff_hist[0] if len(veff_hist) >= 1 else v1
        veff2 = veff_hist[1] if len(veff_hist) >= 2 else veff1
        veff3 = veff_hist[2] if len(veff_hist) >= 3 else veff2

        sa = sigma.to(device=device, dtype=dtype).view(B)
        sa_n = sigma_next.to(device=device, dtype=dtype).view(B)
        ha = (sa - sa_n).clamp(min=1e-5)

        h1_val = float(h_hist[0]) if len(h_hist) >= 1 else float(ha[0].item())
        h2_val = float(h_hist[1]) if len(h_hist) >= 2 else h1_val
        h1_b = torch.full((B,), max(h1_val, 1e-5), device=device, dtype=dtype)
        h2_b = torch.full((B,), max(h2_val, 1e-5), device=device, dtype=dtype)

        sv_b = sigma_vid.to(device=device, dtype=dtype).view(B)
        hv_b = h_vid.to(device=device, dtype=dtype).view(B)
        if isinstance(is_i2v, torch.Tensor):
            i2v_b = is_i2v.to(device=device, dtype=dtype).view(B)
        else:
            i2v_b = torch.full((B,), float(is_i2v), device=device, dtype=dtype)

        if scale_global_prev is None:
            s_glob_prev = torch.ones((B, 1, 1), device=device, dtype=dtype)
        else:
            s_glob_prev = scale_global_prev.to(device=device, dtype=dtype).view(B, 1, 1)

        step_feats = torch.stack(
            [
                sa,
                sa_n,
                ha,
                torch.log(ha + 1e-4) * 0.25,
                torch.log((ha + 1e-4) / (h1_b + 1e-4)).clamp(-2.0, 2.0) * 0.5,
                torch.log((ha + 1e-4) / (h2_b + 1e-4)).clamp(-2.0, 2.0) * 0.5,
                has_h1,
                has_h2,
                has_h3,
                sv_b,
                hv_b,
                i2v_b,
            ],
            dim=-1,
        )
        cond = self.cond_mlp(step_feats)

        raw_ms = self.multistep_head(cond).view(B, 5, C, 1)
        c_ab1 = 0.65 * torch.tanh(raw_ms[:, 0]) * has_h1.view(B, 1, 1)
        c_ab2 = 0.45 * torch.tanh(raw_ms[:, 1]) * has_h2.view(B, 1, 1)
        c_ab3 = 0.30 * torch.tanh(raw_ms[:, 2]) * has_h3.view(B, 1, 1)
        c_mom = 0.55 * torch.tanh(raw_ms[:, 3]) * has_h1.view(B, 1, 1)
        c_exp = 0.25 * torch.tanh(raw_ms[:, 4])

        v_ms = (
            v_pred
            + c_ab1 * (v_pred - v1)
            + c_ab2 * (v1 - v2)
            + c_ab3 * (v2 - v3)
            + c_mom * (veff1 - v_pred)
            + c_exp * z_t
        )

        rms_v = torch.sqrt(v_pred.float().pow(2).mean(dim=(1, 2), keepdim=True) + self.eps_rms ** 2).to(dtype)
        inv_rms = 1.0 / rms_v
        inv_disp = 1.0 / (rms_v * s_glob_prev.clamp(min=0.25))

        v_t = v_pred * inv_rms
        v1_t = (v1 * inv_rms) * has_h1.view(B, 1, 1)
        v2_t = (v2 * inv_rms) * has_h2.view(B, 1, 1)
        v3_t = (v3 * inv_rms) * has_h3.view(B, 1, 1)
        dz1_t = (veff1 * inv_disp) * has_h1.view(B, 1, 1)
        dz2_t = (veff2 * inv_disp) * has_h2.view(B, 1, 1)
        dz3_t = (veff3 * inv_disp) * has_h3.view(B, 1, 1)

        z0_est = z_t + self.velocity_sign * sa.view(B, 1, 1) * v_pred
        z0_rms = torch.sqrt(z0_est.float().pow(2).mean(dim=(1, 2), keepdim=True) + self.eps_rms ** 2).to(dtype)
        z0_t = z0_est / z0_rms

        x_in = torch.cat([v_t, v1_t, v2_t, v3_t, dz1_t, dz2_t, dz3_t, z0_t], dim=1)

        e0 = self.enc0(self.stem(x_in), cond)
        e1 = self.enc1(self.down1(e0), cond)
        b = self.bot2(self.bot_attn(self.bot1(self.down2(e1), cond)), cond)

        b_pool = b.mean(dim=2)
        log_ds = 0.45 * torch.tanh(self.global_scale_mlp(torch.cat([b_pool, cond], dim=-1)))
        s_glob_new = (s_glob_prev * torch.exp(log_ds.view(B, 1, 1))).clamp(0.40, 2.20)

        u1 = F.interpolate(b, size=e1.shape[2:], mode="linear", align_corners=False)
        d1 = self.dec1(self.up1_proj(torch.cat([u1, e1], dim=1)), cond)

        u0 = F.interpolate(d1, size=e0.shape[2:], mode="linear", align_corners=False)
        d0 = self.out_norm(self.dec0(self.up0_proj(torch.cat([u0, e0], dim=1)), cond))

        d_raw = self.dir_head(d0) * rms_v
        local_scale = torch.exp(0.35 * torch.tanh(self.local_scale_head(d0)))
        v_eff_pre = s_glob_new * local_scale * v_ms + d_raw

        z_next = z_t + self.velocity_sign * ha.view(B, 1, 1) * v_eff_pre

        z_std = z_t.float().std(dim=(1, 2), keepdim=True).clamp(min=0.5).to(dtype)
        lim = 7.0 * z_std
        excess = z_next.abs() - lim
        z_clamped = z_next.sign() * (lim + z_std * torch.tanh(excess.clamp(min=0.0) / z_std))
        z_next = torch.where(excess > 0.0, z_clamped, z_next)

        v_eff_actual = (z_next - z_t) / (self.velocity_sign * ha.view(B, 1, 1))
        return z_next, v_eff_actual, s_glob_new


# ==============================================================================
# 5. UNIFIED NeDOOmniODESolverV2 (Video Hi/Lo + Audio + Schedules + InnerRefiner)
# ==============================================================================

class NeDOOmniODESolverV2(nn.Module):
    """Complete NeDO-Solver v2 for MiniMax-H3 (Joint FL2VA I2V + T2VA, Video + Stereo Audio)."""

    def __init__(
        self,
        video_channels: int = 24,
        audio_channels: int = 32,
        c0: int = 80,
        c1: int = 128,
        c2: int = 192,
        c3: int = 224,
        cond_dim: int = 96,
        audio_c0: int = 96,
        audio_c1: int = 144,
        audio_c2: int = 192,
        audio_cond_dim: int = 64,
        sigma_split: float = MINIMAX_SIGMA_SPLIT,
        drop_path: float = 0.05,
        use_inner_refiner: bool = True,
        refiner_iters: int = 4,
    ):
        super().__init__()
        self.video_channels = video_channels
        self.audio_channels = audio_channels
        self.sigma_split = float(sigma_split)

        # Regime-split Video Solvers (Hi: sigma_v >= 0.923, Lo: sigma_v < 0.923)
        self.solver_hi = NeDOH3VideoBranchV2(
            latent_channels=video_channels,
            c0=c0, c1=c1, c2=c2, c3=c3, cond_dim=cond_dim,
            use_regime_gate=False, drop_path=drop_path, velocity_sign=1.0,
        )
        self.solver_lo = NeDOH3VideoBranchV2(
            latent_channels=video_channels,
            c0=c0, c1=c1, c2=c2, c3=c3, cond_dim=cond_dim,
            use_regime_gate=True, drop_path=drop_path, velocity_sign=1.0,
        )

        # Upgraded 1D ConvNeXt Stereo Audio Solver
        self.audio_solver = NeDOH3AudioBranchV2(
            latent_channels=audio_channels,
            c0=audio_c0, c1=audio_c1, c2=audio_c2, cond_dim=audio_cond_dim,
            velocity_sign=1.0,
        )

        # Co-optimized Coupled Video+Audio Learned Sigma Schedules for 8st, 6st, and 4st!
        self.sched_8 = LearnedOmniSigmaSchedule(8, shift_v=12.0, shift_a=3.0)
        self.sched_6 = LearnedOmniSigmaSchedule(6, shift_v=12.0, shift_a=3.0)
        self.sched_4 = LearnedOmniSigmaSchedule(4, shift_v=12.0, shift_a=3.0)

        # True NeDO Inner-Loop Final Variational Refiner for 24-ch video latents (0 DiT calls!)
        if use_inner_refiner:
            self.inner_refiner = NeDOLatentInnerRefiner(
                latent_channels=video_channels,
                hidden=56,
                cond_dim=32,
                num_iters=refiner_iters,
            )
        else:
            self.inner_refiner = None

    def count_parameters(self) -> dict[str, int]:
        n_hi = self.solver_hi.count_parameters()
        n_lo = self.solver_lo.count_parameters()
        n_aud = self.audio_solver.count_parameters()
        n_ref = self.inner_refiner.count_parameters() if self.inner_refiner is not None else 0
        n_sch = sum(
            sum(p.numel() for p in m.parameters())
            for m in (self.sched_8, self.sched_6, self.sched_4)
        )
        return {
            "solver_hi": n_hi,
            "solver_lo": n_lo,
            "audio_solver": n_aud,
            "inner_refiner": n_ref,
            "sigma_sched": n_sch,
            "total": n_hi + n_lo + n_aud + n_ref + n_sch,
            "active_video_per_step": max(n_hi, n_lo),
        }

    def get_learned_sigmas(self, num_steps: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if num_steps == 8:
            return self.sched_8.get_sigmas()
        if num_steps == 6:
            return self.sched_6.get_sigmas()
        if num_steps == 4:
            return self.sched_4.get_sigmas()
        return None

    def step_video(
        self,
        z_t: torch.Tensor,
        v_pred: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        is_i2v: float | torch.Tensor = 1.0,
        v_hist: Optional[list[torch.Tensor]] = None,
        veff_hist: Optional[list[torch.Tensor]] = None,
        h_hist: Optional[list[float]] = None,
        rid_hist: Optional[list[int]] = None,
        scale_global_prev: Optional[torch.Tensor] = None,
        regime_id: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if regime_id is None:
            is_low = float(sigma.flatten()[0].item()) < self.sigma_split
            rid = torch.full((z_t.shape[0],), 1.0 if is_low else 0.0, device=z_t.device, dtype=z_t.dtype)
        else:
            is_low = float(regime_id.flatten()[0].item()) >= 0.5
            rid = regime_id
        branch = self.solver_lo if is_low else self.solver_hi
        return branch.forward_step(
            z_t=z_t, v_pred=v_pred, sigma=sigma, sigma_next=sigma_next,
            is_i2v=is_i2v, v_hist=v_hist, veff_hist=veff_hist,
            h_hist=h_hist, rid_hist=rid_hist,
            scale_global_prev=scale_global_prev, regime_id=rid,
        )

    def step_audio(
        self,
        z_t: torch.Tensor,
        v_pred: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        sigma_vid: torch.Tensor,
        h_vid: torch.Tensor,
        is_i2v: float | torch.Tensor = 1.0,
        v_hist: Optional[list[torch.Tensor]] = None,
        veff_hist: Optional[list[torch.Tensor]] = None,
        h_hist: Optional[list[float]] = None,
        scale_global_prev: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.audio_solver.forward_step(
            z_t=z_t, v_pred=v_pred, sigma=sigma, sigma_next=sigma_next,
            sigma_vid=sigma_vid, h_vid=h_vid, is_i2v=is_i2v,
            v_hist=v_hist, veff_hist=veff_hist, h_hist=h_hist,
            scale_global_prev=scale_global_prev,
        )

    def refine_final(self, z0_hat: torch.Tensor, num_iters: Optional[int] = None) -> torch.Tensor:
        if self.inner_refiner is None:
            return z0_hat
        return self.inner_refiner(z0_hat, num_iters=num_iters)

    @torch.no_grad()
    def sample_minimax_h3(
        self,
        dit,
        refined_text: torch.Tensor,
        z_v0: torch.Tensor,
        z_a0: torch.Tensor,
        num_steps: int = 6,
        sigmas_v: Optional[torch.Tensor] = None,
        sigmas_a: Optional[torch.Tensor] = None,
        use_learned_sigmas: bool = True,
        token_tags: Optional[list[int]] = None,
        kf_latent: Optional[torch.Tensor] = None,
        apply_inner_refiner: bool = True,
        record_trajectory: bool = False,
        bf16_solver: bool = True,
    ) -> dict:
        """Full live MiniMax-H3 sampling for BOTH FL2VA I2V (kf_latent!=None) and T2VA (kf_latent==None)."""
        device = z_v0.device
        is_i2v = kf_latent is not None and token_tags is not None
        i2v_val = 1.0 if is_i2v else 0.0

        if sigmas_v is None or sigmas_a is None:
            learned = self.get_learned_sigmas(num_steps) if use_learned_sigmas else None
            if learned is not None:
                sv, sa = learned[0].to(device=device, dtype=torch.float32), learned[1].to(device=device, dtype=torch.float32)
            else:
                sv, _ = make_minimax_h3_sigmas(num_steps + 1, shift=12.0)
                sa, _ = make_minimax_h3_sigmas(num_steps + 1, shift=3.0)
                sv, sa = sv.to(device=device, dtype=torch.float32), sa.to(device=device, dtype=torch.float32)
        else:
            sv = sigmas_v.to(device=device, dtype=torch.float32)
            sa = sigmas_a.to(device=device, dtype=torch.float32)

        N = len(sv) - 1
        zv = z_v0.to(device=device, dtype=torch.float32).clone()
        za_flat = z_a0[0].permute(1, 0, 2).contiguous().to(device=device, dtype=torch.float32)  # [2, 32, T_a]

        vhist = SolverHistoryV2()
        ahist = SolverHistoryV2()

        rec_zv = [zv[0].cpu().to(torch.float16)] if record_trajectory else None
        rec_vv = [] if record_trajectory else None
        rec_za = [z_a0[0].cpu().to(torch.float16)] if record_trajectory else None
        rec_va = [] if record_trajectory else None

        torch.cuda.synchronize()
        t_all0 = time.perf_counter()
        dit_sec = 0.0
        solver_ms = 0.0

        for k in range(N):
            sv0_f, sv1_f = float(sv[k].item()), float(sv[k + 1].item())
            sa0_f, sa1_f = float(sa[k].item()), float(sa[k + 1].item())
            hv_f = max(sv0_f - sv1_f, 1e-5)
            ha_f = max(sa0_f - sa1_f, 1e-5)

            za_in = za_flat.permute(1, 0, 2).unsqueeze(0).contiguous()  # [1, 32, 2, T_a]
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            if is_i2v:
                vv, va = dit.forward_fl2va(zv, za_in, refined_text, token_tags, kf_latent, sv0_f, sa0_f)
            else:
                vv, va = dit.forward_t2va(zv, za_in, refined_text, sv0_f, sa0_f)
            torch.cuda.synchronize()
            dit_sec += time.perf_counter() - td0

            va_flat = va[0].permute(1, 0, 2).contiguous()  # [2, 32, T_a]
            if record_trajectory:
                rec_vv.append(vv[0].cpu().to(torch.float16))
                rec_va.append(va[0].cpu().to(torch.float16))

            ts0 = time.perf_counter()
            cur_rid = 1 if sv0_f < self.sigma_split else 0
            sv0_t = torch.tensor([sv0_f], device=device, dtype=torch.float32)
            sv1_t = torch.tensor([sv1_f], device=device, dtype=torch.float32)
            sa0_t = torch.tensor([sa0_f, sa0_f], device=device, dtype=torch.float32)
            sa1_t = torch.tensor([sa1_f, sa1_f], device=device, dtype=torch.float32)
            hv_t = torch.tensor([hv_f, hv_f], device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_solver):
                zv_nxt, v_eff, s_v_new = self.step_video(
                    z_t=zv, v_pred=vv, sigma=sv0_t, sigma_next=sv1_t,
                    is_i2v=i2v_val,
                    v_hist=vhist.v_hist, veff_hist=vhist.veff_hist,
                    h_hist=vhist.h_hist, rid_hist=vhist.eid_hist,
                    scale_global_prev=vhist.scale_global,
                )
                za_nxt, a_eff, s_a_new = self.step_audio(
                    z_t=za_flat, v_pred=va_flat, sigma=sa0_t, sigma_next=sa1_t,
                    sigma_vid=sv0_t.expand(2), h_vid=hv_t,
                    is_i2v=i2v_val,
                    v_hist=ahist.v_hist, veff_hist=ahist.veff_hist,
                    h_hist=ahist.h_hist, scale_global_prev=ahist.scale_global,
                )
            zv = zv_nxt.float()
            za_flat = za_nxt.float()
            torch.cuda.synchronize()
            solver_ms += (time.perf_counter() - ts0) * 1000.0

            vhist.push(vv.float(), v_eff.float(), hv_f, cur_rid, s_v_new.float(), max_his=3)
            ahist.push(va_flat.float(), a_eff.float(), ha_f, 0, s_a_new.float(), max_his=3)

            if record_trajectory:
                rec_zv.append(zv[0].cpu().to(torch.float16))
                rec_za.append(za_flat.permute(1, 0, 2).contiguous().cpu().to(torch.float16))

        refiner_ms = 0.0
        if apply_inner_refiner and self.inner_refiner is not None:
            tr0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_solver):
                zv = self.refine_final(zv).float()
            torch.cuda.synchronize()
            refiner_ms = (time.perf_counter() - tr0) * 1000.0

        total_sec = time.perf_counter() - t_all0
        out = {
            "z_v": zv,
            "z_a": za_flat.permute(1, 0, 2).unsqueeze(0).contiguous(),
            "dit_sec": dit_sec,
            "solver_ms": solver_ms,
            "refiner_ms": refiner_ms,
            "total_sec": total_sec,
            "sigmas_v": sv.detach().cpu(),
            "sigmas_a": sa.detach().cpu(),
        }
        if record_trajectory:
            out["zv_traj"] = torch.stack(rec_zv, dim=0)
            out["vv_traj"] = torch.stack(rec_vv, dim=0)
            out["za_traj"] = torch.stack(rec_za, dim=0)
            out["va_traj"] = torch.stack(rec_va, dim=0)
        return out
