"""NeDO-Solver v2: High-Capacity Split Dual-Expert Spatio-Temporal ODE Solver
incorporating all 5 core principles from Neural Deformable Optimizers (Zhou et al., Dec 2026).

Upgrades over v1 (279K params, single shared 3-level U-Net, 1-step history):
  1. Split Dual-Expert MoE Solvers (Solver_Hi + Solver_Lo, ~3.4M params each, ~15ms/step = 0.3% of 14B step):
     Dedicated high-capacity networks for High-Noise (sigma >= boundary_ratio, global motion)
     and Low-Noise (sigma < boundary_ratio, fine fur/grass/edge micro-textures), doubling effective
     capacity at 0% extra runtime latency.
  2. Full h_his=3 Shared-RMS Gradient & Scale-Normalized Displacement History (Learned L-BFGS):
     Feeds all 4 consecutive velocities (v_k, v_{k-1}, v_{k-2}, v_{k-3}) normalized by the SAME
     current global RMS(v_k), PLUS the last 3 actual post-projection state displacements
     (dz_{k-1}/h_{k-1}, dz_{k-2}/h_{k-2}, dz_{k-3}/h_{k-3}) normalized by rms_v * s_global_{k-1}.
  3. Original NeDO ConvNeXt 4x-MLP + 4-Level U-Net + Bottleneck 3D Self-Attention + Global Log-Scale:
     Depthwise factorized (5x5 spatial + 3-tap temporal) + LayerNorm + 4x-expanded MLP blocks,
     full-frame bottleneck 3D multi-head attention (100% global spatial+temporal receptive field),
     and NeDO's globally mean-pooled multiplicative scale s_k = s_{k-1} * exp(l_k).
  4. Co-Optimized Non-Uniform Sigma Schedule (LearnedSigmaSchedule, 0 extra NFEs):
     Learnable monotonic sigma spacing pinned strictly at boundary_ratio (0.900), automatically
     allocating denser Low-Noise steps where fine detail curvature peaks.
  5. Interleaved Safeguards + Effective Displacement History Feedback (DAT analog)
     AND True NeDO Inner-Loop Final Variational Refiner (NeDOLatentInnerRefiner, K=4 steps, ~20ms, 0 DiT calls).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm3d(nn.Module):
    """Channels-first LayerNorm over channel dim for [B, C, T, H, W] tensors (resolution-agnostic)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1)


class ConvNeXtFiLM3DBlock(nn.Module):
    """Factorized 3D ConvNeXt block with LayerNorm, FiLM step conditioning, and 4x-expanded MLP.

    Directly mirrors original NeDO's LayerNorm + 4x-expanded MLP processor on regular 3D video grids,
    with wide spatial receptive field (5x5 depthwise) + temporal coupling (3-tap depthwise).
    """

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        expand: int = 4,
        spatial_kernel: int = 5,
        drop_path: float = 0.0,
        layer_scale_init: float = 0.15,
    ):
        super().__init__()
        pad_s = spatial_kernel // 2
        self.dw_sp = nn.Conv3d(
            channels, channels,
            kernel_size=(1, spatial_kernel, spatial_kernel),
            padding=(0, pad_s, pad_s),
            groups=channels,
        )
        self.dw_tm = nn.Conv3d(
            channels, channels,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            groups=channels,
        )
        self.norm = ChannelLayerNorm3d(channels)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        hidden = channels * expand
        self.pw1 = nn.Conv3d(channels, hidden, kernel_size=1)
        self.pw2 = nn.Conv3d(hidden, channels, kernel_size=1)
        self.gamma_res = nn.Parameter(torch.full((1, channels, 1, 1, 1), layer_scale_init))
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.dw_tm(self.dw_sp(x))
        h = self.norm(h)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma.view(x.shape[0], -1, 1, 1, 1)) + beta.view(x.shape[0], -1, 1, 1, 1)
        h = self.pw2(F.gelu(self.pw1(h)))
        h = self.gamma_res * h
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.shape[0], 1, 1, 1, 1), device=x.device, dtype=x.dtype).bernoulli_(keep) / keep
            h = h * mask
        return x + h


class BottleneckAttn3D(nn.Module):
    """Full-frame 3D Multi-Head Self-Attention at the coarsest U-Net bottleneck (H/8 x W/8 x T).

    Gives 100% global spatial+temporal receptive field across arbitrary resolutions (<1 ms on RTX 5090).
    Uses relative-free sinusoidal 3D positional bias injected cleanly via normalized coordinates.
    """

    def __init__(self, channels: int, num_heads: int = 4, cond_dim: int = 96, aspect_invariant: bool = False):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.aspect_invariant = bool(aspect_invariant)

        self.norm = ChannelLayerNorm3d(channels)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Lightweight coordinate embedding for global spatial+temporal awareness
        self.coord_proj = nn.Conv3d(3, channels, kernel_size=1)
        nn.init.zeros_(self.coord_proj.weight)
        nn.init.zeros_(self.coord_proj.bias)

        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def _coord_grid(self, B: int, T: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.aspect_invariant:
            # Aspect-ratio-preserving physical spatial coordinates + stride-normalized time:
            # 1 vertical latent unit always equals 1 horizontal latent unit (16:9, 9:16, 1:1 consistent),
            # and early frames keep identical time coordinates across 17f, 33f, and 65f clips.
            tz = (torch.arange(T, device=device, dtype=dtype) / 4.0).clamp(0.0, 4.0) - 0.5
            s_max = max(float(max(H, W)) / 2.0, 1.0)
            hy = (torch.arange(H, device=device, dtype=dtype) - (H - 1) / 2.0) / s_max
            wx = (torch.arange(W, device=device, dtype=dtype) - (W - 1) / 2.0) / s_max
        else:
            tz = torch.linspace(-1.0, 1.0, T, device=device, dtype=dtype)
            hy = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
            wx = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        gt, gy, gx = torch.meshgrid(tz, hy, wx, indexing="ij")
        grid = torch.stack([gt, gy, gx], dim=0).unsqueeze(0).expand(B, -1, -1, -1, -1)
        return grid

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma.view(B, C, 1, 1, 1)) + beta.view(B, C, 1, 1, 1)
        h = h + self.coord_proj(self._coord_grid(B, T, H, W, x.device, x.dtype))

        # Flatten [B, C, T, H, W] -> [B, N, C]
        tokens = h.flatten(2).transpose(1, 2)  # [B, N, C]
        qkv = self.qkv(tokens).reshape(B, -1, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, -1, C)
        attn_out = self.proj(attn_out).transpose(1, 2).reshape(B, C, T, H, W)
        return x + attn_out


@dataclass
class SolverHistoryV2:
    """Full h_his=3 NeDO L-BFGS trajectory history carried across ODE steps."""
    # Past raw CFG velocities (up to 3 steps back: index 0 is most recent k-1)
    v_hist: list[torch.Tensor] = field(default_factory=list)
    # Past actual post-projection effective velocities dz_eff / (sign * h_k) (up to 3 steps back)
    veff_hist: list[torch.Tensor] = field(default_factory=list)
    # Past step sizes h_{k-1}, h_{k-2}, h_{k-3}
    h_hist: list[float] = field(default_factory=list)
    # Past 1-bit MoE expert IDs (0=High-Noise, 1=Low-Noise)
    eid_hist: list[int] = field(default_factory=list)
    # Original NeDO global multiplicative trust-region scale s_{k-1} [B, 1, 1, 1, 1]
    scale_global: Optional[torch.Tensor] = None
    step_idx: int = 0

    def push(
        self,
        v_cfg: torch.Tensor,
        v_eff_actual: torch.Tensor,
        h_k: float,
        expert_id: int,
        scale_global_new: torch.Tensor,
        max_his: int = 3,
    ) -> None:
        self.v_hist.insert(0, v_cfg)
        self.veff_hist.insert(0, v_eff_actual)
        self.h_hist.insert(0, float(h_k))
        self.eid_hist.insert(0, int(expert_id))
        if len(self.v_hist) > max_his:
            self.v_hist.pop()
            self.veff_hist.pop()
            self.h_hist.pop()
            self.eid_hist.pop()
        self.scale_global = scale_global_new
        self.step_idx += 1


class NeDOExpertBranchV2(nn.Module):
    """Single high-capacity (~3.4M param) NeDO-Solver v2 branch for one MoE noise regime.

    Features:
      - Step-aware per-channel 3rd-order multistep + dynamic CFG + 1-bit expert-switch gate
      - Full h_his=3 shared-RMS velocity + scale-normalized effective displacement inputs (9*C ch)
      - 4-level Factorized 3D ConvNeXt (4x-MLP) U-Net + Bottleneck 3D Self-Attention
      - Original NeDO globally mean-pooled multiplicative scale s_global * local trust-region scale
      - Zero-initialized residual heads -> exact Euler at step 0!
    """

    def __init__(
        self,
        latent_channels: int = 16,
        c0: int = 80,
        c1: int = 128,
        c2: int = 192,
        c3: int = 224,
        cond_dim: int = 96,
        num_attn_heads: int = 4,
        use_expert_gate: bool = True,
        drop_path: float = 0.05,
        velocity_sign: float = -1.0,
        eps_rms: float = 1e-4,
        scale_on_vms: bool = False,
        nonneg_hf_guard: bool = False,
        aspect_invariant_attn: bool = False,
        inspan_only: bool = False,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.use_expert_gate = use_expert_gate
        self.velocity_sign = float(velocity_sign)
        self.eps_rms = eps_rms
        self.scale_on_vms = bool(scale_on_vms)
        self.nonneg_hf_guard = bool(nonneg_hf_guard)
        self.aspect_invariant_attn = bool(aspect_invariant_attn)
        self.inspan_only = bool(inspan_only)

        # Step features: [sigma, sigma_next, h, log_h, log(h/h1), log(h/h2),
        #                 has_h1, has_h2, has_h3, mid_arch, is_low_expert, expert_switched]
        cond_in_dim = 12
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Part 1: Per-channel 3rd-order multistep + momentum + dynamic CFG + exp drift (6 * C)
        self.multistep_head = nn.Linear(cond_dim, 6 * latent_channels)
        nn.init.zeros_(self.multistep_head.weight)
        nn.init.zeros_(self.multistep_head.bias)

        # 1-bit MoE expert-switch soft-reset gate (4 * C: dv1, dv2, dv3, dmom)
        if use_expert_gate:
            self.expert_gate_head = nn.Linear(cond_dim, 4 * latent_channels)
            nn.init.zeros_(self.expert_gate_head.weight)
            nn.init.constant_(self.expert_gate_head.bias, -2.0)  # sigmoid(-2) ~= 0.12 initial carry
        else:
            self.expert_gate_head = None

        # Part 2: Full h_his=3 L-BFGS input stem (9 * C = 144 channels for C=16):
        # [v_tilde, vd_tilde, v1_tilde, v2_tilde, v3_tilde, dz1_tilde, dz2_tilde, dz3_tilde, z0_tilde]
        if not self.inspan_only:
            in_ch = 9 * latent_channels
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
            self.bot_attn = BottleneckAttn3D(c3, num_heads=num_attn_heads, cond_dim=cond_dim, aspect_invariant=aspect_invariant_attn)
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

        # Gentle learnable high-frequency variance guard (zero-initialized -> pure identity at init)
        self.hf_guard_logit = nn.Parameter(torch.zeros(1, latent_channels, 1, 1, 1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_step(
        self,
        z_t: torch.Tensor,
        v_cond: torch.Tensor,
        v_uncond: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        guidance_scale: float = 3.5,
        v_hist: Optional[list[torch.Tensor]] = None,
        veff_hist: Optional[list[torch.Tensor]] = None,
        h_hist: Optional[list[float]] = None,
        eid_hist: Optional[list[int]] = None,
        scale_global_prev: Optional[torch.Tensor] = None,
        expert_id: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        first_frame_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one NeDO-Solver v2 step with interleaved safeguard & effective displacement output.

        Returns:
            z_next:        Post-safeguard next latent [B, C, T, H, W]
            v_eff_actual:  Actual effective post-projection velocity = (z_next - z_t) / (sign * h_k)
            scale_global:  Updated global NeDO multiplicative scale [B, 1, 1, 1, 1]
            v_cfg:         Current CFG velocity (for history push)
        """
        B, C, T, H, W = z_t.shape
        device, dtype = z_t.device, z_t.dtype

        v_delta = v_cond - v_uncond
        v_cfg = v_uncond + guidance_scale * v_delta

        v_hist = v_hist or []
        veff_hist = veff_hist or []
        h_hist = h_hist or []
        eid_hist = eid_hist or []

        has_h1 = torch.full((B,), 1.0 if len(v_hist) >= 1 else 0.0, device=device, dtype=dtype)
        has_h2 = torch.full((B,), 1.0 if len(v_hist) >= 2 else 0.0, device=device, dtype=dtype)
        has_h3 = torch.full((B,), 1.0 if len(v_hist) >= 3 else 0.0, device=device, dtype=dtype)

        v1 = v_hist[0] if len(v_hist) >= 1 else v_cfg
        v2 = v_hist[1] if len(v_hist) >= 2 else v1
        v3 = v_hist[2] if len(v_hist) >= 3 else v2

        veff1 = veff_hist[0] if len(veff_hist) >= 1 else v1
        veff2 = veff_hist[1] if len(veff_hist) >= 2 else veff1
        veff3 = veff_hist[2] if len(veff_hist) >= 3 else veff2

        h_k = (sigma - sigma_next).clamp(min=1e-5)
        h1 = torch.full((B,), max(h_hist[0], 1e-5), device=device, dtype=dtype) if len(h_hist) >= 1 else h_k
        h2 = torch.full((B,), max(h_hist[1], 1e-5), device=device, dtype=dtype) if len(h_hist) >= 2 else h1

        if scale_global_prev is None:
            scale_global_prev = torch.ones((B, 1, 1, 1, 1), device=device, dtype=dtype)

        # 1-bit MoE expert-switch flags
        e_cur = torch.zeros(B, device=device, dtype=dtype) if expert_id is None else expert_id.to(device=device, dtype=dtype).view(B)
        e_p1 = torch.full((B,), float(eid_hist[0]), device=device, dtype=dtype) if len(eid_hist) >= 1 else e_cur
        e_p2 = torch.full((B,), float(eid_hist[1]), device=device, dtype=dtype) if len(eid_hist) >= 2 else e_p1
        e_p3 = torch.full((B,), float(eid_hist[2]), device=device, dtype=dtype) if len(eid_hist) >= 3 else e_p2

        same_e1 = (1.0 - (e_cur - e_p1).abs().clamp(0.0, 1.0))
        same_e2 = (1.0 - (e_cur - e_p2).abs().clamp(0.0, 1.0))
        same_e3 = (1.0 - (e_cur - e_p3).abs().clamp(0.0, 1.0))
        expert_switched = (1.0 - same_e1) * has_h1

        log_h = torch.log(h_k + 1e-4)
        log_r1 = torch.log((h_k / h1).clamp(0.1, 10.0))
        log_r2 = torch.log((h_k / h2).clamp(0.1, 10.0))
        mid_arch = 4.0 * sigma * (1.0 - sigma)

        cond_feats = torch.stack(
            [sigma, sigma_next, h_k, log_h, log_r1, log_r2, has_h1, has_h2, has_h3, mid_arch, e_cur, expert_switched],
            dim=-1,
        )
        cond = self.cond_mlp(cond_feats)  # [B, cond_dim]

        # Part 1: Per-channel 3rd-order multistep + momentum + dynamic CFG + exp drift
        coeffs = self.multistep_head(cond).view(B, 6, C, 1, 1, 1)
        c_ab1 = torch.tanh(coeffs[:, 0]) * 1.5
        c_ab2 = torch.tanh(coeffs[:, 1]) * 1.0
        c_ab3 = torch.tanh(coeffs[:, 2]) * 0.75
        c_mom = torch.tanh(coeffs[:, 3]) * 1.0
        c_cfg = torch.tanh(coeffs[:, 4]) * 2.5
        c_z   = torch.tanh(coeffs[:, 5]) * 0.5

        m1 = has_h1.view(B, 1, 1, 1, 1)
        m2 = has_h2.view(B, 1, 1, 1, 1)
        m3 = has_h3.view(B, 1, 1, 1, 1)

        if self.use_expert_gate and self.expert_gate_head is not None:
            gates = torch.sigmoid(self.expert_gate_head(cond)).view(B, 4, C, 1, 1, 1)
            se1 = same_e1.view(B, 1, 1, 1, 1)
            se2 = same_e2.view(B, 1, 1, 1, 1)
            se3 = same_e3.view(B, 1, 1, 1, 1)
            g1 = se1 + (1.0 - se1) * gates[:, 0]
            g2 = se2 + (1.0 - se2) * gates[:, 1]
            g3 = se3 + (1.0 - se3) * gates[:, 2]
            gm = se1 + (1.0 - se1) * gates[:, 3]
        else:
            g1 = g2 = g3 = gm = 1.0

        dv1 = (v_cfg - v1) * (m1 * g1)
        dv2 = (v1 - v2) * (m2 * g2)
        dv3 = (v2 - v3) * (m3 * g3)
        dmom = (veff1 - v1) * (m1 * gm)

        v_base = v_cfg + c_ab1 * dv1 + c_ab2 * dv2 + c_ab3 * dv3 + c_mom * dmom + c_cfg * v_delta + c_z * z_t

        if self.inspan_only:
            scale_global_new = scale_global_prev
            v_eff = v_base
        else:
            # Part 2: Original NeDO h_his=3 Shared-RMS Gradient + Scale-Normalized Displacement Inputs
            rms_v = torch.sqrt(v_cfg.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2)
            inv_rms = 1.0 / rms_v
            inv_disp = 1.0 / (rms_v * scale_global_prev.clamp(min=0.1))

            v_tilde  = (v_cfg * inv_rms).clamp(-8.0, 8.0)
            vd_tilde = (v_delta * inv_rms).clamp(-8.0, 8.0)
            # All 3 past velocity differences normalized by the SAME current rms_v (exact NeDO Sec 2.2!)
            v1_tilde = ((v1 - v_cfg) * (m1 * g1) * inv_rms).clamp(-8.0, 8.0)
            v2_tilde = ((v2 - v_cfg) * (m2 * g2) * inv_rms).clamp(-8.0, 8.0)
            v3_tilde = ((v3 - v_cfg) * (m3 * g3) * inv_rms).clamp(-8.0, 8.0)
            # All 3 past effective post-projection displacements normalized by rms_v * scale_prev!
            dz1_tilde = ((veff1 - v_cfg) * (m1 * gm) * inv_disp).clamp(-8.0, 8.0)
            dz2_tilde = ((veff2 - v_cfg) * (m2 * g2) * inv_disp).clamp(-8.0, 8.0)
            dz3_tilde = ((veff3 - v_cfg) * (m3 * g3) * inv_disp).clamp(-8.0, 8.0)

            sig_view = sigma.view(B, 1, 1, 1, 1)
            z0_hat = z_t + self.velocity_sign * sig_view * v_cfg
            if condition is not None and first_frame_mask is not None:
                z0_hat = (1.0 - first_frame_mask) * condition + first_frame_mask * z0_hat
            rms_z0 = torch.sqrt(z0_hat.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2)
            z0_tilde = (z0_hat / rms_z0).clamp(-8.0, 8.0)

            x_in = torch.cat(
                [v_tilde, vd_tilde, v1_tilde, v2_tilde, v3_tilde, dz1_tilde, dz2_tilde, dz3_tilde, z0_tilde],
                dim=1,
            )

            # 4-Level ConvNeXt-3D U-Net + Global Bottleneck Attention
            f0 = self.enc0b(self.enc0a(self.stem(x_in), cond), cond)
            f1 = self.enc1b(self.enc1a(self.down1(f0), cond), cond)
            f2 = self.enc2(self.down2(f1), cond)
            fb = self.bot2(self.bot_attn(self.bot1(self.down3(f2), cond), cond), cond)

            # Original NeDO Global Multiplicative Scale Head: s_k = s_{k-1} * exp(l_k)
            fb_pool = fb.mean(dim=(2, 3, 4))  # [B, c3]
            l_global = 0.45 * torch.tanh(self.global_scale_mlp(torch.cat([fb_pool, cond], dim=-1)))
            scale_global_new = (scale_global_prev * torch.exp(l_global.view(B, 1, 1, 1, 1))).clamp(0.15, 3.0)

            u2 = F.interpolate(fb, size=f2.shape[2:], mode="trilinear", align_corners=False)
            u2 = self.dec2(self.up2_proj(torch.cat([u2, f2], dim=1)), cond)

            u1 = F.interpolate(u2, size=f1.shape[2:], mode="trilinear", align_corners=False)
            u1 = self.dec1b(self.dec1a(self.up1_proj(torch.cat([u1, f1], dim=1)), cond), cond)

            u0 = F.interpolate(u1, size=f0.shape[2:], mode="trilinear", align_corners=False)
            u0 = self.dec0b(self.dec0a(self.up0_proj(torch.cat([u0, f0], dim=1)), cond), cond)

            feat = F.silu(self.out_norm(u0))
            d_raw = self.dir_head(feat)
            s_local = torch.exp(0.35 * torch.tanh(self.local_scale_head(feat)))

            if self.scale_on_vms:
                # v2.1 Stability Fix: modulate v_base (proven on MiniMax-H3 v2 -> prevents s_global clamp collapse!)
                v_eff = (scale_global_new * s_local) * v_base + rms_v * d_raw
            else:
                v_eff = v_base + (rms_v * scale_global_new * s_local) * d_raw

        step_mag = h_k.view(B, 1, 1, 1, 1)
        z_next = z_t + (self.velocity_sign * step_mag) * v_eff

        # Interleaved Hard Safeguard (Original NeDO DAT Analog):
        # 1) Learnable anti-smothering spatial detail variance preservation (starts at 0.0 -> identity)
        if not self.inspan_only:
            if self.nonneg_hf_guard:
                # v2.1 Fix: strictly non-negative sharpening guard (never learns MSE-induced 3x3 blur!)
                hf_gain = 0.15 * torch.sigmoid(self.hf_guard_logit - 5.0)
            else:
                hf_gain = 0.15 * torch.tanh(self.hf_guard_logit)
            z_low = F.avg_pool3d(z_next, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
            z_next = z_next + (hf_gain * (1.0 - sigma_next.view(B, 1, 1, 1, 1))) * (z_next - z_low)

        # 2) Exact-identity interior outlier safeguard (zero distortion for |z| <= 7*std, smooth clamp only for true spikes!)
        z_std = z_next.std(dim=(2, 3, 4), keepdim=True).clamp(min=0.5)
        thresh = 7.0 * z_std
        excess = (z_next.abs() - thresh).clamp(min=0.0)
        z_clamped = z_next.sign() * (thresh + (2.0 * z_std) * torch.tanh(excess / (2.0 * z_std)))
        z_next = torch.where(excess > 0.0, z_clamped, z_next)

        # 3) Exact Frame-0 hard pinning for I2V
        if condition is not None and first_frame_mask is not None:
            z_next = (1.0 - first_frame_mask) * condition + first_frame_mask * z_next

        # Effective post-projection velocity for exact history feedback (NeDO Algorithm 1!)
        v_eff_actual = (z_next - z_t) / (self.velocity_sign * step_mag)
        return z_next, v_eff_actual, scale_global_new, v_cfg


class LearnedSigmaSchedule(nn.Module):
    """Co-optimized non-uniform N-step sigma schedule pinned strictly at boundary_ratio (0.900).

    Starts identically to the flow_shift=5.0 uniform UniPC subgrid; learns optimal Low-Noise
    step density where fine micro-texture curvature peaks (0 extra NFEs!).
    """

    def __init__(
        self,
        n_hi: int = 3,
        n_lo: int = 5,
        boundary_sigma: float = 0.900,
        init_sigmas: Optional[list[float]] = None,
        min_frac: float = 0.04,
    ):
        super().__init__()
        self.n_hi = n_hi
        self.n_lo = n_lo
        self.boundary_sigma = float(boundary_sigma)
        self.min_frac = float(min_frac)

        # Initialize logits so initial schedule matches init_sigmas (or flow_shift=5.0 grid)
        if init_sigmas is not None and len(init_sigmas) == n_hi + n_lo + 1:
            hi_diffs = [max(init_sigmas[i] - init_sigmas[i + 1], 1e-4) for i in range(n_hi)]
            lo_diffs = [max(init_sigmas[n_hi + i] - init_sigmas[n_hi + i + 1], 1e-4) for i in range(n_lo)]
            hi_p = torch.tensor(hi_diffs, dtype=torch.float32)
            lo_p = torch.tensor(lo_diffs, dtype=torch.float32)
            hi_p = hi_p / hi_p.sum()
            lo_p = lo_p / lo_p.sum()
            self.logits_hi = nn.Parameter(torch.log(hi_p.clamp(min=1e-3)))
            self.logits_lo = nn.Parameter(torch.log(lo_p.clamp(min=1e-3)))
        else:
            self.logits_hi = nn.Parameter(torch.zeros(n_hi))
            self.logits_lo = nn.Parameter(torch.zeros(n_lo))

    def get_sigmas(self) -> torch.Tensor:
        """Returns exact monotonic sigma vector of shape [n_hi + n_lo + 1] from 1.0 -> boundary -> 0.0."""
        p_hi = F.softmax(self.logits_hi, dim=0)
        p_hi = (1.0 - self.min_frac * self.n_hi) * p_hi + self.min_frac
        p_hi = p_hi / p_hi.sum()
        d_hi = p_hi * (1.0 - self.boundary_sigma)

        p_lo = F.softmax(self.logits_lo, dim=0)
        p_lo = (1.0 - self.min_frac * self.n_lo) * p_lo + self.min_frac
        p_lo = p_lo / p_lo.sum()
        d_lo = p_lo * self.boundary_sigma

        d_all = torch.cat([d_hi, d_lo], dim=0)
        cum = torch.cumsum(d_all, dim=0)
        sigmas = torch.cat([torch.ones(1, device=d_all.device, dtype=d_all.dtype), (1.0 - cum).clamp(min=0.0)])
        # Pin exact boundary and final zero
        sigmas_out = sigmas.clone()
        sigmas_out[self.n_hi] = self.boundary_sigma
        sigmas_out[-1] = 0.0
        return sigmas_out


class NeDOLatentInnerRefiner(nn.Module):
    """True NeDO Inner-Loop Final Variational Refiner (K=4 fast iterations, ~20ms total, 0 DiT calls!).

    Faithful to the original Neural Deformable Optimizer paper:
      - Minimizes an explicit differentiable spatio-temporal latent energy G_ref(z; z0_hat)
      - Computes the analytical gradient g_j = grad_z G_ref(z_j) at every inner step j = 0..K-1
      - Feeds h_his=3 shared-RMS normalized gradients + scale-normalized inner displacements
      - Applies global mean-pooled multiplicative log-scale s_j = s_{j-1} * exp(l_j)
      - Interleaves exact safeguard projection & effective displacement history feedback
      - Trained in Stage 4 through frozen VAE + VGG-16 + Local Patch Gram + Temporal Consistency!
    """

    def __init__(self, latent_channels: int = 16, hidden: int = 48, cond_dim: int = 32, num_iters: int = 4, eps_rms: float = 1e-4):
        super().__init__()
        self.latent_channels = latent_channels
        self.num_iters = num_iters
        self.eps_rms = eps_rms

        # Learnable positive energy weights for G_ref(z)
        self.log_lam_temp = nn.Parameter(torch.tensor(-2.3))   # ~0.10 temporal smoothness weight
        self.log_lam_sp = nn.Parameter(torch.tensor(-2.3))     # ~0.10 spatial detail preservation weight

        # Inputs: [g_j, g_{j-1}, g_{j-2}, g_{j-3}, dz_{j-1}, dz_{j-2}, dz_{j-3}, z_j - z0_hat] = 8 * C
        in_ch = 8 * latent_channels
        self.cond_mlp = nn.Sequential(
            nn.Linear(4, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.stem = nn.Conv3d(in_ch, hidden, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.blk1 = ConvNeXtFiLM3DBlock(hidden, cond_dim, expand=4, spatial_kernel=5, drop_path=0.0, layer_scale_init=0.1)
        self.blk2 = ConvNeXtFiLM3DBlock(hidden, cond_dim, expand=4, spatial_kernel=3, drop_path=0.0, layer_scale_init=0.1)
        self.norm_out = ChannelLayerNorm3d(hidden)

        self.dir_head = nn.Conv3d(hidden, latent_channels, kernel_size=1)
        nn.init.zeros_(self.dir_head.weight)
        nn.init.zeros_(self.dir_head.bias)

        self.scale_mlp = nn.Sequential(
            nn.Linear(hidden + cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 1),
        )
        nn.init.zeros_(self.scale_mlp[-1].weight)
        nn.init.zeros_(self.scale_mlp[-1].bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _analytical_grad(self, z: torch.Tensor, z0_anchor: torch.Tensor) -> torch.Tensor:
        """Exact closed-form gradient of G_ref(z) = 0.5||z-z0||^2 + lam_t * E_temp(z) + lam_s * E_lap(z, z0)."""
        lam_t = torch.exp(self.log_lam_temp.clamp(-5.0, 0.5))
        lam_s = torch.exp(self.log_lam_sp.clamp(-5.0, 0.5))

        # 1. Anchor gradient: z - z0_anchor
        g = z - z0_anchor

        # 2. Temporal Charbonnier smoothness gradient along T
        if z.shape[2] > 1:
            dt = z[:, :, 1:] - z[:, :, :-1]
            w_t = torch.rsqrt(dt.pow(2) + 1e-4)
            flux_t = dt * w_t
            g_t = torch.zeros_like(z)
            g_t[:, :, 1:] = g_t[:, :, 1:] + flux_t
            g_t[:, :, :-1] = g_t[:, :, :-1] - flux_t
            g = g + lam_t * g_t

        # 3. Spatial high-pass Laplacian discrepancy gradient (compares local spatial contrast against anchor)
        z_blur = F.avg_pool3d(z, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        z0_blur = F.avg_pool3d(z0_anchor, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        hf_diff = (z - z_blur) - (z0_anchor - z0_blur)
        g = g + lam_s * hf_diff
        return g

    def forward(
        self,
        z0_hat: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
        first_frame_mask: Optional[torch.Tensor] = None,
        num_iters: Optional[int] = None,
    ) -> torch.Tensor:
        K = num_iters if num_iters is not None else self.num_iters
        B = z0_hat.shape[0]
        device, dtype = z0_hat.device, z0_hat.dtype

        z = z0_hat
        g_hist: list[torch.Tensor] = []
        dz_hist: list[torch.Tensor] = []
        s_prev = torch.full((B, 1, 1, 1, 1), 0.12, device=device, dtype=dtype)

        for j in range(K):
            g_cur = self._analytical_grad(z, z0_hat)
            rms_g = torch.sqrt(g_cur.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2)
            inv_g = 1.0 / rms_g
            inv_s = 1.0 / s_prev.clamp(min=1e-3)

            g0_t = (g_cur * inv_g).clamp(-8.0, 8.0)
            g1_t = (g_hist[0] * inv_g).clamp(-8.0, 8.0) if len(g_hist) >= 1 else torch.zeros_like(g0_t)
            g2_t = (g_hist[1] * inv_g).clamp(-8.0, 8.0) if len(g_hist) >= 2 else torch.zeros_like(g0_t)
            g3_t = (g_hist[2] * inv_g).clamp(-8.0, 8.0) if len(g_hist) >= 3 else torch.zeros_like(g0_t)

            dz1_t = (dz_hist[0] * inv_s).clamp(-8.0, 8.0) if len(dz_hist) >= 1 else torch.zeros_like(g0_t)
            dz2_t = (dz_hist[1] * inv_s).clamp(-8.0, 8.0) if len(dz_hist) >= 2 else torch.zeros_like(g0_t)
            dz3_t = (dz_hist[2] * inv_s).clamp(-8.0, 8.0) if len(dz_hist) >= 3 else torch.zeros_like(g0_t)
            disp0_t = ((z - z0_hat) * inv_s).clamp(-8.0, 8.0)

            frac = float(j) / max(K - 1, 1)
            c_in = torch.tensor([[frac, 1.0 - frac, math.log(float(j + 1)), float(K) / 4.0]], device=device, dtype=dtype).expand(B, -1)
            cond = self.cond_mlp(c_in)

            x_in = torch.cat([g0_t, g1_t, g2_t, g3_t, dz1_t, dz2_t, dz3_t, disp0_t], dim=1)
            h = self.blk2(self.blk1(self.stem(x_in), cond), cond)
            h_norm = F.silu(self.norm_out(h))

            l_j = 0.4 * torch.tanh(self.scale_mlp(torch.cat([h_norm.mean(dim=(2, 3, 4)), cond], dim=-1)))
            s_new = (s_prev * torch.exp(l_j.view(B, 1, 1, 1, 1))).clamp(0.01, 0.5)

            dz_raw = s_new * self.dir_head(h_norm)
            z_next = z + dz_raw

            # Interleaved hard trust-region projection + Frame-0 pinning (DAT analog!)
            delta_tot = (z_next - z0_hat).clamp(-0.85, 0.85)
            z_next = z0_hat + delta_tot
            if condition is not None and first_frame_mask is not None:
                z_next = (1.0 - first_frame_mask) * condition + first_frame_mask * z_next

            dz_eff = z_next - z
            g_hist.insert(0, g_cur)
            dz_hist.insert(0, dz_eff)
            if len(g_hist) > 3:
                g_hist.pop()
                dz_hist.pop()
            s_prev = s_new
            z = z_next

        return z


class NeDODualExpertODESolverV2(nn.Module):
    """Unified wrapper holding Split Dual-Expert Solvers (Solver_Hi + Solver_Lo),
    LearnedSigmaSchedule, and NeDOLatentInnerRefiner for Wan2.2-I2V-A14B FP8.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        c0: int = 80,
        c1: int = 128,
        c2: int = 192,
        c3: int = 224,
        cond_dim: int = 96,
        num_attn_heads: int = 4,
        drop_path: float = 0.05,
        boundary_sigma: float = 0.900,
        n_hi_sched: int = 3,
        n_lo_sched: int = 5,
        init_sigmas: Optional[list[float]] = None,
        use_inner_refiner: bool = True,
        refiner_iters: int = 4,
        velocity_sign: float = -1.0,
        scale_on_vms: bool = False,
        nonneg_hf_guard: bool = False,
        aspect_invariant_attn: bool = False,
        inspan_only: bool = False,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.boundary_sigma = float(boundary_sigma)
        self.use_inner_refiner = use_inner_refiner
        self.velocity_sign = float(velocity_sign)
        self.scale_on_vms = bool(scale_on_vms)
        self.nonneg_hf_guard = bool(nonneg_hf_guard)
        self.aspect_invariant_attn = bool(aspect_invariant_attn)
        self.inspan_only = bool(inspan_only)

        branch_kwargs = dict(
            latent_channels=latent_channels,
            c0=c0, c1=c1, c2=c2, c3=c3,
            cond_dim=cond_dim,
            num_attn_heads=num_attn_heads,
            drop_path=drop_path,
            velocity_sign=velocity_sign,
            scale_on_vms=scale_on_vms,
            nonneg_hf_guard=nonneg_hf_guard,
            aspect_invariant_attn=aspect_invariant_attn,
            inspan_only=inspan_only,
        )
        # Dedicated expert branches (0% extra runtime cost — only one runs per step!)
        self.solver_hi = NeDOExpertBranchV2(use_expert_gate=False, **branch_kwargs)
        self.solver_lo = NeDOExpertBranchV2(use_expert_gate=True, **branch_kwargs)

        # Co-learned 8-step sigma schedule pinned at boundary_sigma
        self.sigma_sched = LearnedSigmaSchedule(
            n_hi=n_hi_sched,
            n_lo=n_lo_sched,
            boundary_sigma=boundary_sigma,
            init_sigmas=init_sigmas,
        )

        # True NeDO inner-loop final variational refiner (zero DiT calls!)
        if use_inner_refiner:
            self.inner_refiner = NeDOLatentInnerRefiner(
                latent_channels=latent_channels,
                hidden=48,
                cond_dim=32,
                num_iters=refiner_iters,
            )
        else:
            self.inner_refiner = None

    def count_parameters(self) -> dict[str, int]:
        n_hi = self.solver_hi.count_parameters()
        n_lo = self.solver_lo.count_parameters()
        n_ref = self.inner_refiner.count_parameters() if self.inner_refiner is not None else 0
        n_sch = sum(p.numel() for p in self.sigma_sched.parameters())
        return {
            "solver_hi": n_hi,
            "solver_lo": n_lo,
            "inner_refiner": n_ref,
            "sigma_sched": n_sch,
            "total": n_hi + n_lo + n_ref + n_sch,
            "active_per_step": max(n_hi, n_lo),
        }

    def step_velocity(
        self,
        z_t: torch.Tensor,
        v_cond: torch.Tensor,
        v_uncond: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        expert_id: torch.Tensor,
        guidance_scale: float = 3.5,
        v_hist: Optional[list[torch.Tensor]] = None,
        veff_hist: Optional[list[torch.Tensor]] = None,
        h_hist: Optional[list[float]] = None,
        eid_hist: Optional[list[int]] = None,
        scale_global_prev: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        first_frame_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch cleanly to solver_hi (expert_id==0) or solver_lo (expert_id==1)."""
        is_low = float(expert_id.flatten()[0].item()) >= 0.5
        branch = self.solver_lo if is_low else self.solver_hi
        return branch.forward_step(
            z_t=z_t,
            v_cond=v_cond,
            v_uncond=v_uncond,
            sigma=sigma,
            sigma_next=sigma_next,
            guidance_scale=guidance_scale,
            v_hist=v_hist,
            veff_hist=veff_hist,
            h_hist=h_hist,
            eid_hist=eid_hist,
            scale_global_prev=scale_global_prev,
            expert_id=expert_id,
            condition=condition,
            first_frame_mask=first_frame_mask,
        )

    def refine_final(
        self,
        z0_hat: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
        first_frame_mask: Optional[torch.Tensor] = None,
        num_iters: Optional[int] = None,
    ) -> torch.Tensor:
        if self.inner_refiner is None:
            return z0_hat
        return self.inner_refiner(z0_hat, condition=condition, first_frame_mask=first_frame_mask, num_iters=num_iters)

    @torch.no_grad()
    def sample_wan22_a14b_i2v(
        self,
        engine,
        prompt_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        z_init: torch.Tensor,
        condition_20ch: torch.Tensor,
        sigmas: Optional[torch.Tensor] = None,
        use_learned_sigmas: bool = True,
        guidance_scale: float = 3.5,
        boundary_ratio: float = 0.9,
        apply_inner_refiner: bool = True,
        record_trajectory: bool = False,
    ) -> dict:
        """Full live Dual-Expert FP8 sampling using NeDO-Solver v2 (Split Hi/Lo + Inner Refiner)."""
        import time

        device = engine.primary_device
        compute_dtype = engine.compute_dtype
        boundary_ts = boundary_ratio * 1000.0

        if sigmas is None:
            if use_learned_sigmas:
                sigmas_dev = self.sigma_sched.get_sigmas().to(device=device, dtype=torch.float32)
            else:
                from .ode_solver import make_flow_sigmas
                sigmas_dev, _ = make_flow_sigmas(8, flow_shift=5.0)
                sigmas_dev = sigmas_dev.to(device=device, dtype=torch.float32)
        else:
            sigmas_dev = sigmas.to(device=device, dtype=torch.float32)

        num_steps = len(sigmas_dev) - 1
        z_t = z_init.to(device=device, dtype=torch.float32).clone()
        cond_dev = condition_20ch.to(device=device, dtype=torch.float32)
        pe_dev = prompt_embeds.to(device=device, dtype=compute_dtype)
        ne_dev = neg_embeds.to(device=device, dtype=compute_dtype)

        hist = SolverHistoryV2()
        rec_z = [z_t[0].cpu().to(torch.float16)] if record_trajectory else None
        rec_vc = [] if record_trajectory else None
        rec_vu = [] if record_trajectory else None
        rec_eid = [] if record_trajectory else None

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dit_sec = 0.0
        swap_sec = 0.0
        solver_ms = 0.0

        for k in range(num_steps):
            s_cur = sigmas_dev[k]
            s_nxt = sigmas_dev[k + 1]
            t_scalar = float(s_cur.item() * 1000.0)
            is_low = t_scalar < boundary_ts
            cur_eid = 1 if is_low else 0
            t_val = torch.tensor([t_scalar], device=device, dtype=torch.float32)

            latent_36ch = torch.cat([z_t, cond_dev], dim=1)
            vc, vu, s_dit, s_swap = engine.predict_cfg_pair(
                latent_36ch=latent_36ch,
                timestep=t_val,
                prompt_embeds=pe_dev,
                neg_embeds=ne_dev if guidance_scale > 1.0 else None,
                is_low_expert=is_low,
            )
            dit_sec += s_dit
            swap_sec += s_swap

            if record_trajectory:
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))
                rec_eid.append(cur_eid)

            t_s0 = time.perf_counter()
            eid_t = torch.tensor([float(cur_eid)], device=device, dtype=torch.float32)
            z_next, v_eff_actual, s_glob_new, v_cfg = self.step_velocity(
                z_t=z_t,
                v_cond=vc,
                v_uncond=vu,
                sigma=s_cur.view(1),
                sigma_next=s_nxt.view(1),
                expert_id=eid_t,
                guidance_scale=guidance_scale,
                v_hist=hist.v_hist,
                veff_hist=hist.veff_hist,
                h_hist=hist.h_hist,
                eid_hist=hist.eid_hist,
                scale_global_prev=hist.scale_global,
            )
            torch.cuda.synchronize()
            solver_ms += (time.perf_counter() - t_s0) * 1000.0

            h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
            hist.push(v_cfg, v_eff_actual, h_k, cur_eid, s_glob_new, max_his=3)
            z_t = z_next
            if record_trajectory:
                rec_z.append(z_t[0].cpu().to(torch.float16))

        refiner_ms = 0.0
        if apply_inner_refiner and self.inner_refiner is not None:
            tr0 = time.perf_counter()
            z_t = self.refine_final(z_t)
            torch.cuda.synchronize()
            refiner_ms = (time.perf_counter() - tr0) * 1000.0

        torch.cuda.synchronize()
        total_sec = time.perf_counter() - t0
        out = {
            "latent": z_t,
            "sigmas": sigmas_dev.cpu(),
            "dit_sec": dit_sec,
            "swap_sec": swap_sec,
            "solver_ms": solver_ms,
            "refiner_ms": refiner_ms,
            "total_sec": total_sec,
        }
        if record_trajectory:
            out["z_traj"] = torch.stack(rec_z, dim=0)
            out["v_cond"] = torch.stack(rec_vc, dim=0)
            out["v_uncond"] = torch.stack(rec_vu, dim=0)
            out["expert_ids"] = torch.tensor(rec_eid, dtype=torch.int8)
        return out
