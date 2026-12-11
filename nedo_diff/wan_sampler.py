"""Wan2.1-T2V-1.3B sampler using official UniPCMultistepScheduler + NeDO-Diff proximal guidance."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import torch

from .compat import apply_diffusers_compat
from .latent_energy import LatentConstraintSpec, LatentVideoProximalEnergy, hard_project_latent
from .video_optimizer import NeDOVideoOptimizer

apply_diffusers_compat()
from diffusers import UniPCMultistepScheduler

OFFICIAL_WAN_NEG_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)


@dataclass
class WanGuidedOutput:
    method: str
    video: torch.Tensor            # [1, 3, T, H, W] in [0, 1]
    latent: torch.Tensor           # [1, 16, T', H', W'] normalized Wan latent
    total_sec: float
    inner_opt_ms: float
    mean_energy: float
    mask_l1_err: float


def decode_wan_latent(vae, z_norm: torch.Tensor) -> torch.Tensor:
    """Denormalize and decode Wan2.1 3D latent [B, 16, T', H', W'] -> video [B, 3, T, H, W] in [0, 1]."""
    mean = torch.tensor(vae.config.latents_mean, device=z_norm.device, dtype=z_norm.dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=z_norm.device, dtype=z_norm.dtype).view(1, -1, 1, 1, 1)
    z = z_norm * std + mean
    with torch.no_grad():
        vid = vae.decode(z.to(vae.dtype), return_dict=False)[0]
    return ((vid.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _solve_inner_adam(
    energy_fn: LatentVideoProximalEnergy,
    spec: LatentConstraintSpec,
    num_iters: int = 40,
    lr: float = 0.15,
    enforce_mask: bool = True,
) -> torch.Tensor:
    z = spec.z_anchor.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(num_iters):
        z_prev = z.detach().clone()
        opt.zero_grad()
        loss = energy_fn(z, spec).sum()
        loss.backward()
        opt.step()
        if enforce_mask and spec.mask is not None:
            with torch.no_grad():
                z.copy_(hard_project_latent(z_prev, z.detach() - z_prev, spec, enforce_mask=True))
    return z.detach()


def sample_wan_guided(
    pipe,
    prompt: str,
    negative_prompt: str = OFFICIAL_WAN_NEG_PROMPT,
    height: int = 480,
    width: int = 832,
    num_frames: int = 17,
    num_inference_steps: int = 35,
    guidance_scale: float = 5.0,
    seed: int = 42,
    method: str = "nedo",
    constraint_template: Optional[LatentConstraintSpec] = None,
    nedo_opt: Optional[NeDOVideoOptimizer] = None,
    nedo_iters: int = 10,
    adam_iters: int = 40,
    reg_anneal_start: float = 0.25,
    reg_anneal_end: float = 0.60,
    mask_stop_frac: float = 0.85,
) -> WanGuidedOutput:
    """Run Wan2.1 using its EXACT official 2nd-order UniPCMultistepScheduler.

    When method == 'unconstrained', this is bit-for-bit equivalent to official WanPipeline.
    When guided ('nedo', 'adam', 'repaint'), NeDO optimizes the clean estimate z_hat_0 -> z0*
    during early/mid structure formation (progress < reg_anneal_end), converts z0* back into
    the equivalent Rectified Flow velocity v_guided = (z_t - z0*) / sigma, and hands it cleanly
    to official UniPCMultistepScheduler. Final 40% of steps run pure un-blurred Wan2.1 UniPC
    so textures remain publication-grade sharp!
    """
    device = pipe.transformer.device
    tf_dtype = pipe.transformer.dtype
    energy_fn = LatentVideoProximalEnergy(eps_temp=1e-2)

    with torch.no_grad():
        prompt_embeds, neg_embeds = pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=(guidance_scale > 1.0),
            num_videos_per_prompt=1,
            max_sequence_length=256,
            device=device,
        )
        prompt_embeds = prompt_embeds.to(tf_dtype)
        neg_embeds = neg_embeds.to(tf_dtype) if neg_embeds is not None else None

    # Fresh official UniPCMultistepScheduler per call (exact Wan2.1 recommended solver)
    sched = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(num_inference_steps, device=device)
    timesteps = sched.timesteps
    sigmas = sched.sigmas  # length num_inference_steps + 1, ends at 0.0

    gen = torch.Generator(device=device).manual_seed(seed)
    t_lat = (num_frames - 1) // 4 + 1
    h_lat = height // 8
    w_lat = width // 8
    z_t = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

    torch.cuda.synchronize()
    t_all_0 = time.perf_counter()
    inner_ms_total = 0.0
    step_energies = []

    for step_i, t in enumerate(timesteps):
        sigma = float(sigmas[step_i].item())
        t_batch = t.expand(1)

        with torch.no_grad():
            z_in = z_t.to(tf_dtype)
            v_cond = pipe.transformer(
                hidden_states=z_in,
                timestep=t_batch,
                encoder_hidden_states=prompt_embeds,
                return_dict=False,
            )[0].float()

            if guidance_scale > 1.0 and neg_embeds is not None:
                v_uncond = pipe.transformer(
                    hidden_states=z_in,
                    timestep=t_batch,
                    encoder_hidden_states=neg_embeds,
                    return_dict=False,
                )[0].float()
                v_pred = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v_pred = v_cond

        progress = step_i / max(num_inference_steps, 1)

        if method == "unconstrained" or constraint_template is None or sigma < 1e-4:
            v_step = v_pred
        else:
            z_hat_0 = z_t - sigma * v_pred

            # Smooth cosine annealing of regularization weights (0 in final 40% for sharp details!)
            if progress <= reg_anneal_start:
                reg_mult = 1.0
            elif progress >= reg_anneal_end:
                reg_mult = 0.0
            else:
                frac = (progress - reg_anneal_start) / max(reg_anneal_end - reg_anneal_start, 1e-6)
                reg_mult = 0.5 * (1.0 + math.cos(math.pi * frac))

            apply_mask = (constraint_template.mask is not None) and (progress < mask_stop_frac)
            lam_t_now = float(constraint_template.lam_temp) * reg_mult
            lam_s_now = float(constraint_template.lam_spatial) * reg_mult
            lam_d_now = float(constraint_template.lam_down) * reg_mult

            if not apply_mask and lam_t_now == 0.0 and lam_s_now == 0.0 and lam_d_now == 0.0:
                # Pure official Wan2.1 UniPC detail refinement phase!
                v_step = v_pred
            else:
                w_prior_t = float(0.6 + 3.0 * (1.0 - sigma) ** 2)
                spec_t = LatentConstraintSpec(
                    z_anchor=z_hat_0,
                    w_prior=w_prior_t,
                    mask=constraint_template.mask if apply_mask else None,
                    z_obs=constraint_template.z_obs if apply_mask else None,
                    lam_mask=constraint_template.lam_mask if apply_mask else 0.0,
                    y_down=constraint_template.y_down,
                    down_factor=constraint_template.down_factor,
                    lam_down=lam_d_now,
                    flow_lat=constraint_template.flow_lat,
                    lam_temp=lam_t_now,
                    lam_spatial=lam_s_now,
                    coarse_warp_pool=constraint_template.coarse_warp_pool,
                    clamp_range=constraint_template.clamp_range,
                )

                torch.cuda.synchronize()
                ti0 = time.perf_counter()

                if method == "repaint" or (lam_t_now == 0.0 and lam_s_now == 0.0 and lam_d_now == 0.0):
                    z0_star = hard_project_latent(z_hat_0, torch.zeros_like(z_hat_0), spec_t, enforce_mask=apply_mask)
                elif method == "adam":
                    z0_star = _solve_inner_adam(energy_fn, spec_t, num_iters=adam_iters, lr=0.15, enforce_mask=apply_mask)
                elif method == "nedo":
                    assert nedo_opt is not None
                    proj_fn = (
                        (lambda z, dz: hard_project_latent(z, dz, spec_t, enforce_mask=True))
                        if apply_mask
                        else (lambda z, dz: (z + dz).clamp(spec_t.clamp_range[0], spec_t.clamp_range[1]))
                    )
                    tr = nedo_opt.solve(
                        energy_fn,
                        spec_t,
                        z_init=z_hat_0,
                        num_iters=nedo_iters,
                        init_scale=0.5,
                        projection_fn=proj_fn,
                    )
                    z0_star = tr.latent
                else:
                    raise ValueError(f"Unknown method: {method}")

                torch.cuda.synchronize()
                inner_ms_total += (time.perf_counter() - ti0) * 1000.0
                if reg_mult > 0.0:
                    step_energies.append(float(energy_fn(z0_star, spec_t).mean().item()))

                # Map optimized clean latent z0* back to exact Rectified Flow velocity for UniPC!
                v_step = (z_t - z0_star) / sigma

        with torch.no_grad():
            z_t = sched.step(v_step, t, z_t, return_dict=False)[0]

    # Measure final constraint adherence on known mask (if present)
    if (
        method != "unconstrained"
        and constraint_template is not None
        and constraint_template.mask is not None
        and constraint_template.z_obs is not None
    ):
        mask_l1 = float(
            (((z_t - constraint_template.z_obs).abs() * constraint_template.mask).sum()
             / constraint_template.mask.sum().clamp(min=1.0)).item()
        )
    else:
        mask_l1 = 0.0

    torch.cuda.synchronize()
    total_sec = time.perf_counter() - t_all_0

    video = decode_wan_latent(pipe.vae, z_t)
    return WanGuidedOutput(
        method=method,
        video=video,
        latent=z_t.detach(),
        total_sec=total_sec,
        inner_opt_ms=inner_ms_total,
        mean_energy=float(sum(step_energies) / max(len(step_energies), 1)),
        mask_l1_err=mask_l1,
    )
