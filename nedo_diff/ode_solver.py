"""NeDO-Solver: Learned 3D Spatio-Temporal ODE Integrator for Fast, High-Fidelity Video Diffusion.

Wraps a 100% frozen Rectified Flow video DiT (e.g., Wan2.1-T2V-1.3B) so 8-10 steps match
the 50-step teacher ODE trajectory (5x-6x speedup) with sharper details and lower drift
than classical UniPC / Euler solvers.

Architecture combines two zero-initialized residual components on top of exact Euler:
  1. Step-Aware Per-Channel Multistep + Dynamic CFG Integrator (~3K params):
     Learns per-latent-channel higher-order Adams-Bashforth curvature weights, momentum
     carry-over, exponential-integrator drift, and step-size-aware CFG damping/boosting
     conditioned on (sigma_k, sigma_{k+1}, h_k, log(h_k), h_k/h_{k-1}, has_hist1, has_hist2).
  2. NeDO 3D Spatio-Temporal Mini-U-Net Curvature & Detail Corrector (~185K params):
     Uses NeDO scale-invariant global-RMS normalization, factorized (2D spatial + 1D temporal)
     3-level FiLM-conditioned Mini-U-Net, and multiplicative spatio-temporal trust-region
     scaling s_k(t, x, y) to capture local motion/texture ODE curvature across arbitrary
     resolutions and frame counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact sub-indices of Wan2.1's 50-step (flow_shift=3.0) teacher grid
TEACHER_SUBGRIDS = {
    "10_shift5": [0, 3, 7, 10, 14, 19, 24, 29, 35, 42, 50],
    "8_shift5":  [0, 4, 8, 13, 19, 25, 32, 40, 50],
    "6_shift5":  [0, 5, 11, 18, 27, 38, 50],
    "12_shift5": [0, 2, 5, 8, 11, 15, 19, 24, 29, 35, 41, 46, 50],
    "10_shift3": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
    "8_shift3":  [0, 6, 12, 19, 25, 31, 38, 44, 50],
}


def make_flow_sigmas(num_steps: int, flow_shift: float = 5.0, num_train_timesteps: int = 1000) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact diffusers UniPCMultistepScheduler flow-shifted (sigmas, timesteps) schedule."""
    from .compat import apply_diffusers_compat
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler

    sched = UniPCMultistepScheduler(
        num_train_timesteps=num_train_timesteps,
        use_flow_sigmas=True,
        flow_shift=flow_shift,
        prediction_type="flow_prediction",
        final_sigmas_type="zero",
    )
    sched.set_timesteps(num_steps)
    return sched.sigmas.float().clone(), sched.timesteps.clone()


@dataclass
class SolverHistory:
    """Running ODE trajectory history carried between inference steps."""
    v_prev1: Optional[torch.Tensor] = None       # v_{k-1} (CFG velocity)
    v_prev2: Optional[torch.Tensor] = None       # v_{k-2}
    v_eff_prev: Optional[torch.Tensor] = None    # effective NeDO velocity from step k-1
    h_prev: float = 0.1
    scale: Optional[torch.Tensor] = None         # [B, 1, T', H', W'] NeDO trust-region scale s_{k-1}
    prev_expert_id: Optional[int] = None         # 1-bit MoE expert id at step k-1 (0=high-noise, 1=low-noise)
    prev2_expert_id: Optional[int] = None        # 1-bit MoE expert id at step k-2
    step_idx: int = 0


class FiLMFactorized3DBlock(nn.Module):
    """Lightweight factorized (2D spatial + 1D temporal) residual block with step FiLM modulation."""

    def __init__(self, channels: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, channels), channels)
        self.conv_sp = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.norm2 = nn.GroupNorm(min(groups, channels), channels)
        self.conv_tm = nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv_sp(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = gamma.view(x.shape[0], -1, 1, 1, 1)
        beta = beta.view(x.shape[0], -1, 1, 1, 1)
        h = self.norm2(h) * (1.0 + gamma) + beta
        h = self.conv_tm(F.silu(h))
        return x + h


class NeDOVideoODESolver(nn.Module):
    """3D Spatio-Temporal Learned ODE Solver for Frozen Wan2.1 Rectified Flow."""

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_channels: int = 40,
        mid_channels: int = 56,
        cond_dim: int = 48,
        use_3d_unet: bool = True,
        use_spatial_scale: bool = True,
        use_cfg_decomp: bool = True,
        use_expert_gate: bool = False,
        velocity_sign: float = -1.0,
        eps_rms: float = 1e-4,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.use_3d_unet = use_3d_unet
        self.use_spatial_scale = use_spatial_scale
        self.use_cfg_decomp = use_cfg_decomp
        self.use_expert_gate = use_expert_gate
        self.velocity_sign = float(velocity_sign)
        self.eps_rms = eps_rms

        # Step-feature embedding: [sigma, sigma_next, h, log(h), h/h_prev, has_h1, has_h2, sigma*(1-sigma)]
        # + optional 2 MoE features when use_expert_gate=True: [is_low_expert (1-bit), expert_switched (1-bit)]
        cond_in_dim = 10 if use_expert_gate else 8
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Part 1: Per-channel higher-order multistep + dynamic CFG + exponential drift integrator
        # Outputs 5 * C coefficients: c_ab1, c_ab2, c_mom, c_cfg, c_z
        self.multistep_head = nn.Linear(cond_dim, 5 * latent_channels)
        nn.init.zeros_(self.multistep_head.weight)
        nn.init.zeros_(self.multistep_head.bias)

        # Optional 1-bit MoE expert-switch gate (for Dual-Expert models like Wan2.2-A14B at boundary_ratio):
        # Soft-resets per-channel multistep & momentum history across High-Noise -> Low-Noise handoff,
        # eliminating the classical UniPC multistep kink at boundary_ratio.
        if use_expert_gate:
            self.expert_gate_head = nn.Linear(cond_dim, 3 * latent_channels)
            nn.init.zeros_(self.expert_gate_head.weight)
            nn.init.constant_(self.expert_gate_head.bias, -2.0)  # sigmoid(-2.0) ~= 0.12 initial cross-boundary carry
        else:
            self.expert_gate_head = None

        # Part 2: Factorized 3D Mini-U-Net for spatio-temporal curvature & texture correction
        # Inputs: [v_tilde, v_delta_tilde, dv1_tilde, dmom_tilde, z0_tilde] = 5 * 16 = 80 channels
        in_ch = 5 * latent_channels
        if use_3d_unet:
            self.stem = nn.Sequential(
                nn.Conv3d(in_ch, hidden_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                nn.GroupNorm(8, hidden_channels),
                nn.SiLU(),
                nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            )
            self.enc0 = FiLMFactorized3DBlock(hidden_channels, cond_dim)

            self.down1 = nn.Conv3d(hidden_channels, mid_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.enc1 = FiLMFactorized3DBlock(mid_channels, cond_dim)

            self.down2 = nn.Conv3d(mid_channels, mid_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.bottleneck = FiLMFactorized3DBlock(mid_channels, cond_dim)

            self.up1_proj = nn.Conv3d(mid_channels * 2, mid_channels, kernel_size=1)
            self.dec1 = FiLMFactorized3DBlock(mid_channels, cond_dim)

            self.up0_proj = nn.Conv3d(mid_channels + hidden_channels, hidden_channels, kernel_size=1)
            self.dec0 = FiLMFactorized3DBlock(hidden_channels, cond_dim)

            self.out_norm = nn.GroupNorm(8, hidden_channels)
            self.dir_head = nn.Conv3d(hidden_channels, latent_channels, kernel_size=1)
            nn.init.zeros_(self.dir_head.weight)
            nn.init.zeros_(self.dir_head.bias)

            if use_spatial_scale:
                self.scale_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
                nn.init.zeros_(self.scale_head.weight)
                nn.init.zeros_(self.scale_head.bias)
            else:
                self.scale_head = None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _build_cond(
        self,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        h_prev: torch.Tensor,
        has_h1: torch.Tensor,
        has_h2: torch.Tensor,
        is_low_expert: Optional[torch.Tensor] = None,
        expert_switched: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = (sigma - sigma_next).clamp(min=1e-5)
        log_h = torch.log(h + 1e-4)
        ratio = (h / (h_prev.clamp(min=1e-5))).clamp(0.1, 10.0)
        log_ratio = torch.log(ratio)
        mid_arch = 4.0 * sigma * (1.0 - sigma)
        feat_list = [sigma, sigma_next, h, log_h, log_ratio, has_h1, has_h2, mid_arch]
        if self.use_expert_gate:
            if is_low_expert is None:
                is_low_expert = torch.zeros_like(sigma)
            if expert_switched is None:
                expert_switched = torch.zeros_like(sigma)
            feat_list.extend([is_low_expert, expert_switched])
        feats = torch.stack(feat_list, dim=-1)
        return self.cond_mlp(feats)

    def step_velocity(
        self,
        z_t: torch.Tensor,
        v_cond: torch.Tensor,
        v_uncond: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        guidance_scale: float = 5.0,
        v_prev1: Optional[torch.Tensor] = None,
        v_prev2: Optional[torch.Tensor] = None,
        v_eff_prev: Optional[torch.Tensor] = None,
        h_prev: Optional[torch.Tensor] = None,
        scale_prev: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        first_frame_mask: Optional[torch.Tensor] = None,
        expert_id: Optional[torch.Tensor] = None,
        prev_expert_id: Optional[torch.Tensor] = None,
        prev2_expert_id: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict NeDO effective step velocity v_eff and next state z_next = z_t + sign*(sigma - sigma_next)*v_eff.

        All latent inputs are [B, C, T', H', W'] float32; sigma/sigma_next/h_prev/expert_id are [B] float32.
        For Dual-Expert MoE models (use_expert_gate=True), expert_id is a 1-bit flag: 0.0=High-Noise, 1.0=Low-Noise.
        Returns: (z_next, v_eff, scale_new)
        """
        B, C, T, H, W = z_t.shape
        device, dtype = z_t.device, z_t.dtype

        v_delta = v_cond - v_uncond
        v_cfg = v_uncond + guidance_scale * v_delta

        has_h1 = torch.ones(B, device=device, dtype=dtype) if v_prev1 is not None else torch.zeros(B, device=device, dtype=dtype)
        has_h2 = torch.ones(B, device=device, dtype=dtype) if v_prev2 is not None else torch.zeros(B, device=device, dtype=dtype)

        if v_prev1 is None:
            v_prev1 = v_cfg
        if v_prev2 is None:
            v_prev2 = v_prev1
        if v_eff_prev is None:
            v_eff_prev = v_prev1
        if h_prev is None:
            h_prev = (sigma - sigma_next).clamp(min=1e-5)
        if scale_prev is None:
            scale_prev = torch.ones((B, 1, T, H, W), device=device, dtype=dtype)

        # 1-bit Dual-Expert MoE boundary indicators
        is_low_expert = None
        expert_switched = None
        same_e1 = None
        same_e2 = None
        if self.use_expert_gate:
            e_cur = torch.zeros(B, device=device, dtype=dtype) if expert_id is None else expert_id.to(device=device, dtype=dtype).view(B)
            e_p1 = e_cur if prev_expert_id is None else prev_expert_id.to(device=device, dtype=dtype).view(B)
            e_p2 = e_p1 if prev2_expert_id is None else prev2_expert_id.to(device=device, dtype=dtype).view(B)
            is_low_expert = e_cur
            same_e1 = (1.0 - (e_cur - e_p1).abs().clamp(0.0, 1.0))  # 1 if same expert as k-1, else 0
            same_e2 = (1.0 - (e_cur - e_p2).abs().clamp(0.0, 1.0))  # 1 if same expert as k-2, else 0
            expert_switched = (1.0 - same_e1) * has_h1

        cond = self._build_cond(
            sigma, sigma_next, h_prev, has_h1, has_h2,
            is_low_expert=is_low_expert,
            expert_switched=expert_switched,
        )  # [B, cond_dim]

        # Part 1: Step-aware per-channel multistep + dynamic CFG + exponential drift
        coeffs = self.multistep_head(cond).view(B, 5, C, 1, 1, 1)
        c_ab1 = torch.tanh(coeffs[:, 0]) * 1.5
        c_ab2 = torch.tanh(coeffs[:, 1]) * 1.0
        c_mom = torch.tanh(coeffs[:, 2]) * 1.0
        c_cfg = torch.tanh(coeffs[:, 3]) * 2.5 if self.use_cfg_decomp else torch.zeros_like(coeffs[:, 3])
        c_z   = torch.tanh(coeffs[:, 4]) * 0.5

        m1 = has_h1.view(B, 1, 1, 1, 1)
        m2 = has_h2.view(B, 1, 1, 1, 1)

        if self.use_expert_gate and self.expert_gate_head is not None:
            gates = torch.sigmoid(self.expert_gate_head(cond)).view(B, 3, C, 1, 1, 1)
            se1 = same_e1.view(B, 1, 1, 1, 1)
            se2 = same_e2.view(B, 1, 1, 1, 1)
            g_ab1 = se1 + (1.0 - se1) * gates[:, 0]
            g_ab2 = se2 + (1.0 - se2) * gates[:, 1]
            g_mom = se1 + (1.0 - se1) * gates[:, 2]
            dv1 = (v_cfg - v_prev1) * (m1 * g_ab1)
            dv2 = (v_prev1 - v_prev2) * (m2 * g_ab2)
            dmom = (v_eff_prev - v_prev1) * (m1 * g_mom)
        else:
            dv1 = (v_cfg - v_prev1) * m1
            dv2 = (v_prev1 - v_prev2) * m2
            dmom = (v_eff_prev - v_prev1) * m1

        v_base = v_cfg + c_ab1 * dv1 + c_ab2 * dv2 + c_mom * dmom + c_cfg * v_delta + c_z * z_t

        # Part 2: NeDO 3D Spatio-Temporal Mini-U-Net residual
        scale_new = scale_prev
        if self.use_3d_unet:
            rms_v = torch.sqrt(v_cfg.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2)
            v_tilde = (v_cfg / rms_v).clamp(-8.0, 8.0)
            vd_tilde = (v_delta / rms_v).clamp(-8.0, 8.0) if self.use_cfg_decomp else torch.zeros_like(v_tilde)
            dv1_tilde = (dv1 / rms_v).clamp(-8.0, 8.0)
            dmom_tilde = (dmom / rms_v).clamp(-8.0, 8.0)

            sig_view = sigma.view(B, 1, 1, 1, 1)
            z0_hat = z_t + self.velocity_sign * sig_view * v_cfg
            if condition is not None and first_frame_mask is not None:
                z0_hat = (1.0 - first_frame_mask) * condition + first_frame_mask * z0_hat
            rms_z0 = torch.sqrt(z0_hat.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps_rms ** 2)
            z0_tilde = (z0_hat / rms_z0).clamp(-8.0, 8.0)

            x_in = torch.cat([v_tilde, vd_tilde, dv1_tilde, dmom_tilde, z0_tilde], dim=1)

            f0 = self.enc0(self.stem(x_in), cond)
            f1 = self.enc1(self.down1(f0), cond)
            fb = self.bottleneck(self.down2(f1), cond)

            u1 = F.interpolate(fb, size=f1.shape[2:], mode="trilinear", align_corners=False)
            u1 = self.dec1(self.up1_proj(torch.cat([u1, f1], dim=1)), cond)

            u0 = F.interpolate(u1, size=f0.shape[2:], mode="trilinear", align_corners=False)
            u0 = self.dec0(self.up0_proj(torch.cat([u0, f0], dim=1)), cond)

            feat = F.silu(self.out_norm(u0))
            d_raw = self.dir_head(feat)

            if self.scale_head is not None:
                log_ds = 0.5 * torch.tanh(self.scale_head(feat))
                scale_new = (scale_prev * torch.exp(log_ds)).clamp(0.1, 3.0)
            else:
                scale_new = scale_prev

            v_eff = v_base + (rms_v * scale_new) * d_raw
        else:
            v_eff = v_base

        step_mag = (sigma - sigma_next).view(B, 1, 1, 1, 1)  # positive (sigma_k - sigma_{k+1})
        z_next = z_t + (self.velocity_sign * step_mag) * v_eff
        if condition is not None and first_frame_mask is not None:
            z_next = (1.0 - first_frame_mask) * condition + first_frame_mask * z_next
        return z_next, v_eff, scale_new

    @torch.no_grad()
    def sample_wan(
        self,
        pipe,
        prompt: str,
        negative_prompt: str,
        sigmas: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        height: int = 320,
        width: int = 512,
        num_frames: int = 17,
        guidance_scale: float = 5.0,
        seed: int = 42,
        prompt_embeds: Optional[torch.Tensor] = None,
        neg_embeds: Optional[torch.Tensor] = None,
        z_init: Optional[torch.Tensor] = None,
        record_trajectory: bool = False,
    ) -> dict:
        """Run full video generation with frozen Wan2.1 DiT + NeDO-Solver."""
        import time

        device = pipe.transformer.device
        tf_dtype = pipe.transformer.dtype
        sigmas_dev = sigmas.to(device=device, dtype=torch.float32)
        num_steps = len(sigmas_dev) - 1

        if prompt_embeds is None or neg_embeds is None:
            pe, ne = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=(guidance_scale > 1.0),
                num_videos_per_prompt=1,
                max_sequence_length=256,
                device=device,
            )
            prompt_embeds = pe.to(tf_dtype)
            neg_embeds = ne.to(tf_dtype) if ne is not None else None

        t_lat, h_lat, w_lat = (num_frames - 1) // 4 + 1, height // 8, width // 8
        if z_init is None:
            gen = torch.Generator(device=device).manual_seed(seed)
            z_t = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)
        else:
            z_t = z_init.to(device=device, dtype=torch.float32).clone()

        hist = SolverHistory()
        rec_z = [z_t[0].cpu().to(torch.float16)] if record_trajectory else None
        rec_vc = [] if record_trajectory else None
        rec_vu = [] if record_trajectory else None

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        solver_ms = 0.0

        for k in range(num_steps):
            s_cur = sigmas_dev[k]
            s_nxt = sigmas_dev[k + 1]
            if timesteps is not None:
                t_val = timesteps[k].to(device=device).expand(1)
            else:
                t_val = torch.floor(s_cur * 1000.0).clamp(0, 999).long().expand(1)

            z_in = z_t.to(tf_dtype)
            vc = pipe.transformer(
                hidden_states=z_in,
                timestep=t_val,
                encoder_hidden_states=prompt_embeds,
                return_dict=False,
            )[0].float()
            if guidance_scale > 1.0 and neg_embeds is not None:
                vu = pipe.transformer(
                    hidden_states=z_in,
                    timestep=t_val,
                    encoder_hidden_states=neg_embeds,
                    return_dict=False,
                )[0].float()
            else:
                vu = vc

            if record_trajectory:
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))

            ts0 = time.perf_counter()
            z_next, v_eff, scale_new = self.step_velocity(
                z_t=z_t,
                v_cond=vc,
                v_uncond=vu,
                sigma=s_cur.view(1),
                sigma_next=s_nxt.view(1),
                guidance_scale=guidance_scale,
                v_prev1=hist.v_prev1,
                v_prev2=hist.v_prev2,
                v_eff_prev=hist.v_eff_prev,
                h_prev=torch.tensor([hist.h_prev], device=device, dtype=torch.float32),
                scale_prev=hist.scale,
            )
            solver_ms += (time.perf_counter() - ts0) * 1000.0

            v_cfg = vu + guidance_scale * (vc - vu)
            hist.v_prev2 = hist.v_prev1
            hist.v_prev1 = v_cfg
            hist.v_eff_prev = v_eff
            hist.h_prev = float((s_cur - s_nxt).item())
            hist.scale = scale_new
            hist.step_idx += 1
            z_t = z_next

            if record_trajectory:
                rec_z.append(z_t[0].cpu().to(torch.float16))

        torch.cuda.synchronize()
        total_sec = time.perf_counter() - t0

        out = {
            "latent": z_t,
            "total_sec": total_sec,
            "solver_ms": solver_ms,
        }
        if record_trajectory:
            out["z_traj"] = torch.stack(rec_z, dim=0)
            out["v_cond"] = torch.stack(rec_vc, dim=0)
            out["v_uncond"] = torch.stack(rec_vu, dim=0)
        return out

    @torch.no_grad()
    def sample_wan22_i2v(
        self,
        transformer,
        prompt_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        z_init: torch.Tensor,
        condition: torch.Tensor,
        first_frame_mask: torch.Tensor,
        sigmas: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        guidance_scale: float = 5.0,
    ) -> dict:
        """Exact Wan2.2-TI2V-5B I2V denoising loop (expand_timesteps=True) using NeDO-Solver."""
        import time

        device = transformer.device
        tf_dtype = transformer.dtype
        sigmas_dev = sigmas.to(device=device, dtype=torch.float32)
        num_steps = len(sigmas_dev) - 1

        cond_dev = condition.to(device=device, dtype=torch.float32)
        mask_dev = first_frame_mask.to(device=device, dtype=torch.float32)
        z_t = (1.0 - mask_dev) * cond_dev + mask_dev * z_init.to(device=device, dtype=torch.float32)
        pe = prompt_embeds.to(device=device, dtype=tf_dtype)
        ne = neg_embeds.to(device=device, dtype=tf_dtype) if neg_embeds is not None else None

        hist = SolverHistory()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        solver_ms = 0.0

        for k in range(num_steps):
            s_cur = sigmas_dev[k]
            s_nxt = sigmas_dev[k + 1]
            if timesteps is not None:
                t_scalar = timesteps[k].to(device=device)
            else:
                t_scalar = torch.floor(s_cur * 1000.0).clamp(0, 999).long()

            latent_model_input = ((1.0 - mask_dev) * cond_dev + mask_dev * z_t).to(tf_dtype)
            # Exact Wan2.2-TI2V-5B per-token expanded timestep (0 on Frame 0, t_scalar on t>=1)
            temp_ts = (mask_dev[0, 0][:, ::2, ::2] * t_scalar).flatten()
            ts_expand = temp_ts.unsqueeze(0).expand(z_t.shape[0], -1)

            with transformer.cache_context("cond"):
                vc = transformer(
                    hidden_states=latent_model_input,
                    timestep=ts_expand,
                    encoder_hidden_states=pe,
                    return_dict=False,
                )[0].float()
            if guidance_scale > 1.0 and ne is not None:
                with transformer.cache_context("uncond"):
                    vu = transformer(
                        hidden_states=latent_model_input,
                        timestep=ts_expand,
                        encoder_hidden_states=ne,
                        return_dict=False,
                    )[0].float()
            else:
                vu = vc

            ts0 = time.perf_counter()
            z_next, v_eff, scale_new = self.step_velocity(
                z_t=z_t,
                v_cond=vc,
                v_uncond=vu,
                sigma=s_cur.view(1),
                sigma_next=s_nxt.view(1),
                guidance_scale=guidance_scale,
                v_prev1=hist.v_prev1,
                v_prev2=hist.v_prev2,
                v_eff_prev=hist.v_eff_prev,
                h_prev=torch.tensor([hist.h_prev], device=device, dtype=torch.float32),
                scale_prev=hist.scale,
                condition=cond_dev,
                first_frame_mask=mask_dev,
            )
            solver_ms += (time.perf_counter() - ts0) * 1000.0

            v_cfg = vu + guidance_scale * (vc - vu)
            hist.v_prev2 = hist.v_prev1
            hist.v_prev1 = v_cfg
            hist.v_eff_prev = v_eff
            hist.h_prev = float((s_cur - s_nxt).item())
            hist.scale = scale_new
            hist.step_idx += 1
            z_t = z_next

        z_t = (1.0 - mask_dev) * cond_dev + mask_dev * z_t
        torch.cuda.synchronize()
        return {
            "latent": z_t,
            "total_sec": time.perf_counter() - t0,
            "solver_ms": solver_ms,
        }

    @torch.no_grad()
    def sample_wan22_a14b_i2v(
        self,
        engine,
        prompt_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        z_init: torch.Tensor,
        condition_20ch: torch.Tensor,
        sigmas: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        guidance_scale: float = 3.5,
        guidance_scale_2: Optional[float] = None,
        boundary_ratio: float = 0.9,
        record_trajectory: bool = False,
    ) -> dict:
        """Exact Wan2.2-I2V-A14B Dual-Expert FP8 MoE denoising loop with 1-bit expert-switch gate.

        Args:
            engine: Wan22A14BFP8Engine exposing `predict_velocity(latent_36ch, timestep, prompt_embeds, is_low_expert)`
            condition_20ch: [B, 20, T', H', W'] = concat([mask_lat_size(4ch), latent_condition(16ch)], dim=1)
            boundary_ratio: 0.9 for Wan2.2-I2V-A14B (t >= 900 -> High-Noise expert 0; t < 900 -> Low-Noise expert 1).
        """
        import time

        device = next(self.parameters()).device
        sigmas_dev = sigmas.to(device=device, dtype=torch.float32)
        num_steps = len(sigmas_dev) - 1
        boundary_timestep = float(boundary_ratio) * 1000.0
        gs2 = guidance_scale if guidance_scale_2 is None else guidance_scale_2

        z_t = z_init.to(device=device, dtype=torch.float32).clone()
        cond_dev = condition_20ch.to(device=device, dtype=torch.float32)

        hist = SolverHistory()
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
            if timesteps is not None:
                t_scalar = float(timesteps[k].item())
                t_tensor = timesteps[k].to(device=device).view(1)
            else:
                t_scalar = float(torch.floor(s_cur * 1000.0).clamp(0, 999).item())
                t_tensor = torch.tensor([t_scalar], device=device, dtype=torch.long)

            is_low = int(t_scalar < boundary_timestep)
            cur_gs = gs2 if is_low else guidance_scale

            latent_36ch = torch.cat([z_t, cond_dev], dim=1)
            vc, vu, step_dit_s, step_swap_s = engine.predict_cfg_pair(
                latent_36ch=latent_36ch,
                timestep=t_tensor,
                prompt_embeds=prompt_embeds,
                neg_embeds=neg_embeds if cur_gs > 1.0 else None,
                is_low_expert=bool(is_low),
            )
            vc = vc.to(device=device, dtype=torch.float32)
            vu = vu.to(device=device, dtype=torch.float32)
            dit_sec += step_dit_s
            swap_sec += step_swap_s

            if record_trajectory:
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))
                rec_eid.append(is_low)

            ts0 = time.perf_counter()
            eid_t = torch.tensor([float(is_low)], device=device, dtype=torch.float32)
            p1_eid_t = None if hist.prev_expert_id is None else torch.tensor([float(hist.prev_expert_id)], device=device, dtype=torch.float32)
            p2_eid_t = None if hist.prev2_expert_id is None else torch.tensor([float(hist.prev2_expert_id)], device=device, dtype=torch.float32)

            z_next, v_eff, scale_new = self.step_velocity(
                z_t=z_t,
                v_cond=vc,
                v_uncond=vu,
                sigma=s_cur.view(1),
                sigma_next=s_nxt.view(1),
                guidance_scale=cur_gs,
                v_prev1=hist.v_prev1,
                v_prev2=hist.v_prev2,
                v_eff_prev=hist.v_eff_prev,
                h_prev=torch.tensor([hist.h_prev], device=device, dtype=torch.float32),
                scale_prev=hist.scale,
                expert_id=eid_t,
                prev_expert_id=p1_eid_t,
                prev2_expert_id=p2_eid_t,
            )
            solver_ms += (time.perf_counter() - ts0) * 1000.0

            v_cfg = vu + cur_gs * (vc - vu)
            hist.v_prev2 = hist.v_prev1
            hist.v_prev1 = v_cfg
            hist.v_eff_prev = v_eff
            hist.h_prev = float((s_cur - s_nxt).item())
            hist.scale = scale_new
            hist.prev2_expert_id = hist.prev_expert_id
            hist.prev_expert_id = is_low
            hist.step_idx += 1
            z_t = z_next

            if record_trajectory:
                rec_z.append(z_t[0].cpu().to(torch.float16))

        torch.cuda.synchronize()
        out = {
            "latent": z_t,
            "total_sec": time.perf_counter() - t0,
            "dit_sec": dit_sec,
            "swap_sec": swap_sec,
            "solver_ms": solver_ms,
        }
        if record_trajectory:
            out["z_traj"] = torch.stack(rec_z, dim=0)
            out["v_cond"] = torch.stack(rec_vc, dim=0)
            out["v_uncond"] = torch.stack(rec_vu, dim=0)
            out["expert_ids"] = torch.tensor(rec_eid, dtype=torch.int8)
        return out


def make_minimax_h3_sigmas(num_sigmas: int, shift: float = 12.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact MiniMaxH3Scheduler schedule (linspace(1,0,N) shifted + unique_consecutive, t = 1 - sigma).

    Returns (sigmas [M], timesteps [M-1]) where M <= num_sigmas and sigmas[-1] == 0.0.
    """
    base = torch.linspace(1.0, 0.0, int(num_sigmas), dtype=torch.float32)
    sigmas = shift * base / (1.0 + (shift - 1.0) * base)
    sigmas = torch.unique_consecutive(sigmas)
    timesteps = 1.0 - sigmas[:-1]
    return sigmas, timesteps


class FiLM1DBlock(nn.Module):
    """Lightweight 1D temporal residual block with step FiLM modulation for stereo audio latents."""

    def __init__(self, channels: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, channels), channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, channels), channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = self.conv2(F.silu(h))
        return x + h


class NeDOAudio1DODESolver(nn.Module):
    """1D Temporal NeDO ODE Solver for MiniMax-H3 32-channel stereo audio latents [B, C, T_a]."""

    def __init__(
        self,
        latent_channels: int = 32,
        hidden_channels: int = 48,
        mid_channels: int = 64,
        cond_dim: int = 48,
        velocity_sign: float = 1.0,
        eps_rms: float = 1e-4,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.velocity_sign = float(velocity_sign)
        self.eps_rms = eps_rms

        # Receives own audio step features (8) + coupled video sigma (2: sigma_vid, h_vid) = 10
        self.cond_mlp = nn.Sequential(
            nn.Linear(10, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        # Per-channel multistep: c_ab1, c_ab2, c_mom, c_z
        self.multistep_head = nn.Linear(cond_dim, 4 * latent_channels)
        nn.init.zeros_(self.multistep_head.weight)
        nn.init.zeros_(self.multistep_head.bias)

        # Inputs: [v_tilde, dv1_tilde, dmom_tilde, z0_tilde] = 4 * C
        in_ch = 4 * latent_channels
        self.stem = nn.Conv1d(in_ch, hidden_channels, kernel_size=3, padding=1)
        self.enc0 = FiLM1DBlock(hidden_channels, cond_dim)
        self.down1 = nn.Conv1d(hidden_channels, mid_channels, kernel_size=3, stride=2, padding=1)
        self.bottleneck = FiLM1DBlock(mid_channels, cond_dim)
        self.up0_proj = nn.Conv1d(mid_channels + hidden_channels, hidden_channels, kernel_size=1)
        self.dec0 = FiLM1DBlock(hidden_channels, cond_dim)

        self.out_norm = nn.GroupNorm(8, hidden_channels)
        self.dir_head = nn.Conv1d(hidden_channels, latent_channels, kernel_size=1)
        nn.init.zeros_(self.dir_head.weight)
        nn.init.zeros_(self.dir_head.bias)
        self.scale_head = nn.Conv1d(hidden_channels, 1, kernel_size=1)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def step_velocity(
        self,
        z_t: torch.Tensor,
        v_pred: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        sigma_vid: Optional[torch.Tensor] = None,
        h_vid: Optional[torch.Tensor] = None,
        v_prev1: Optional[torch.Tensor] = None,
        v_prev2: Optional[torch.Tensor] = None,
        v_eff_prev: Optional[torch.Tensor] = None,
        h_prev: Optional[torch.Tensor] = None,
        scale_prev: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T = z_t.shape
        device, dtype = z_t.device, z_t.dtype

        has_h1 = torch.ones(B, device=device, dtype=dtype) if v_prev1 is not None else torch.zeros(B, device=device, dtype=dtype)
        has_h2 = torch.ones(B, device=device, dtype=dtype) if v_prev2 is not None else torch.zeros(B, device=device, dtype=dtype)
        if v_prev1 is None:
            v_prev1 = v_pred
        if v_prev2 is None:
            v_prev2 = v_prev1
        if v_eff_prev is None:
            v_eff_prev = v_prev1
        h = (sigma - sigma_next).clamp(min=1e-5)
        if h_prev is None:
            h_prev = h
        if scale_prev is None:
            scale_prev = torch.ones((B, 1, T), device=device, dtype=dtype)
        if sigma_vid is None:
            sigma_vid = sigma
        if h_vid is None:
            h_vid = h

        log_h = torch.log(h + 1e-4)
        log_ratio = torch.log((h / h_prev.clamp(min=1e-5)).clamp(0.1, 10.0))
        mid_arch = 4.0 * sigma * (1.0 - sigma)
        feats = torch.stack([sigma, sigma_next, h, log_h, log_ratio, has_h1, has_h2, mid_arch, sigma_vid, h_vid], dim=-1)
        cond = self.cond_mlp(feats)

        coeffs = self.multistep_head(cond).view(B, 4, C, 1)
        c_ab1 = torch.tanh(coeffs[:, 0]) * 1.5
        c_ab2 = torch.tanh(coeffs[:, 1]) * 1.0
        c_mom = torch.tanh(coeffs[:, 2]) * 1.0
        c_z   = torch.tanh(coeffs[:, 3]) * 0.5

        m1 = has_h1.view(B, 1, 1)
        m2 = has_h2.view(B, 1, 1)
        dv1 = (v_pred - v_prev1) * m1
        dv2 = (v_prev1 - v_prev2) * m2
        dmom = (v_eff_prev - v_prev1) * m1

        v_base = v_pred + c_ab1 * dv1 + c_ab2 * dv2 + c_mom * dmom + c_z * z_t

        rms_v = torch.sqrt(v_pred.pow(2).mean(dim=(1, 2), keepdim=True) + self.eps_rms ** 2)
        z0_hat = z_t + self.velocity_sign * sigma.view(B, 1, 1) * v_pred
        rms_z0 = torch.sqrt(z0_hat.pow(2).mean(dim=(1, 2), keepdim=True) + self.eps_rms ** 2)

        x_in = torch.cat([
            (v_pred / rms_v).clamp(-8.0, 8.0),
            (dv1 / rms_v).clamp(-8.0, 8.0),
            (dmom / rms_v).clamp(-8.0, 8.0),
            (z0_hat / rms_z0).clamp(-8.0, 8.0),
        ], dim=1)

        f0 = self.enc0(self.stem(x_in), cond)
        fb = self.bottleneck(self.down1(f0), cond)
        u0 = F.interpolate(fb, size=f0.shape[2:], mode="linear", align_corners=False)
        u0 = self.dec0(self.up0_proj(torch.cat([u0, f0], dim=1)), cond)
        feat = F.silu(self.out_norm(u0))

        d_raw = self.dir_head(feat)
        log_ds = 0.5 * torch.tanh(self.scale_head(feat))
        scale_new = (scale_prev * torch.exp(log_ds)).clamp(0.1, 3.0)

        v_eff = v_base + (rms_v * scale_new) * d_raw
        z_next = z_t + (self.velocity_sign * (sigma - sigma_next).view(B, 1, 1)) * v_eff
        return z_next, v_eff, scale_new


class NeDOOmniODESolver(nn.Module):
    """Unified multi-modal NeDO-Solver coupling 3D Video + 1D Stereo Audio for MiniMax-H3."""

    def __init__(
        self,
        video_channels: int = 24,
        audio_channels: int = 32,
        video_hidden: int = 48,
        video_mid: int = 64,
        audio_hidden: int = 48,
        audio_mid: int = 64,
        velocity_sign: float = 1.0,
        use_cfg_decomp: bool = False,
    ):
        super().__init__()
        self.video_solver = NeDOVideoODESolver(
            latent_channels=video_channels,
            hidden_channels=video_hidden,
            mid_channels=video_mid,
            cond_dim=48,
            use_3d_unet=True,
            use_spatial_scale=True,
            use_cfg_decomp=use_cfg_decomp,
            velocity_sign=velocity_sign,
        )
        self.audio_solver = NeDOAudio1DODESolver(
            latent_channels=audio_channels,
            hidden_channels=audio_hidden,
            mid_channels=audio_mid,
            cond_dim=48,
            velocity_sign=velocity_sign,
        )

    def count_parameters(self) -> int:
        return self.video_solver.count_parameters() + self.audio_solver.count_parameters()

