"""End-to-end Wan2.1-T2V-1.3B + NeDO-Diff real video generation benchmark & gallery publisher.

Runs two zero-shot controlled generative video experiments on a frozen Wan2.1-T2V-1.3B model
using our ~210K unsupervised NeDOVideoOptimizer (0 DiT retraining, 0 DiT backprop):

  Experiment A — First-to-Last Keyframe Video Bridging + Temporal Consistency:
    Given real DAVIS Start & End latent keyframes (frames 0 & T-1), generate the middle motion
    guided by a text prompt, comparing:
      1. Reference Real DAVIS Video (Ground Truth)
      2. RePaint (Hard Keyframe Paste — harsh seam/jump)
      3. Inner-Loop Adam (40 iters/step + hard projection)
      4. NeDO-Diff (6 iters/step + interleaved hard projection)

  Experiment B — Video Inpainting (Spatial Box Mask Removal) + Temporal Consistency:
    Mask out a large central moving region across all frames of a real DAVIS clip and
    inpaint it coherently with Wan2.1 + NeDO-Diff vs. RePaint & Inner-Adam.

Saves side-by-side filmstrip PNGs and animated GIFs straight into /mnt/disk2/deflow/outputs/.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_diff.compat import apply_diffusers_compat

apply_diffusers_compat()
from diffusers import AutoencoderKLWan, WanPipeline

from nedo_diff.latent_energy import LatentConstraintSpec
from nedo_diff.video_optimizer import NeDOVideoOptimizer
from nedo_diff.video_viz import (
    save_side_by_side_gif,
    save_video_comparison_strip,
    video_tensor_to_uint8,
)
from nedo_diff.wan_sampler import decode_wan_latent, sample_wan_guided


def pick_best_device() -> torch.device:
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def temporal_flicker_l1(vid: torch.Tensor) -> float:
    """Mean frame-to-frame L1 difference as a simple temporal smoothness/flicker proxy."""
    return float((vid[:, :, 1:] - vid[:, :, :-1]).abs().mean().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=str(ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"))
    parser.add_argument("--opt-ckpt", type=str, default=str(ROOT / "outputs" / "nedo_wan_opt_ckpt.pt"))
    parser.add_argument("--latents", type=str, default=str(ROOT / "data" / "wan_davis_latents.pt"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    device = pick_best_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load our tiny trained 3D NeDOVideoOptimizer (~210K params)
    opt_ckpt = torch.load(args.opt_ckpt, map_location=device, weights_only=True)
    nedo_opt = NeDOVideoOptimizer(**opt_ckpt["config"]).to(device).eval()
    nedo_opt.load_state_dict(opt_ckpt["model_state"])
    print(f"Loaded NeDOVideoOptimizer ({nedo_opt.num_parameters():,} params)")

    # 2) Load encoded real DAVIS clips (pick a held-out validation clip from the tail)
    pack = torch.load(args.latents, map_location="cpu", weights_only=True)
    names = pack["names"]
    height = int(pack["height"])
    width = int(pack["width"])
    num_frames = int(pack["num_frames"])

    # Pick a clean held-out validation clip (e.g., last few clips weren't in training!)
    val_idx = len(names) - 2
    clip_name = names[val_idx]
    z_real = pack["latents"][val_idx : val_idx + 1].float().to(device)  # [1, 16, T', H', W']
    print(f"Held-out DAVIS validation clip: '{clip_name}' | latent={tuple(z_real.shape)} | video={num_frames}x{height}x{width}")

    # 3) Load frozen Wan2.1-T2V-1.3B in bf16 (fits comfortably on RTX 5090 32GB!)
    print(f"Loading frozen Wan2.1-T2V-1.3B on {torch.cuda.get_device_name(device)}...")
    vae = AutoencoderKLWan.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(
        args.model_dir,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )
    # Keep text_encoder on CPU offload or GPU? On RTX 5090 32GB: UMT5 bf16 ~11GB + DiT ~2.8GB + VAE ~0.5GB = ~15GB!
    pipe.to(device)
    pipe.vae.to(dtype=torch.float32)
    pipe.transformer.eval()
    pipe.vae.eval()

    real_vid = decode_wan_latent(pipe.vae, z_real)
    real_u8 = video_tensor_to_uint8(real_vid)

    prompt = f"A crisp, natural, temporally smooth real-world video of {clip_name.replace('-', ' ')}, steady camera, photorealistic lighting"
    neg_prompt = "blurry, flickering, distorted, artifacts, static, jitter, low quality"
    _, _, t_lat, h_lat, w_lat = z_real.shape

    # =========================================================================
    # Experiment A: First-to-Last Keyframe Bridging (Frames 0 & T-1 observed)
    # =========================================================================
    print(f"\n=== Experiment A: Wan2.1 Keyframe Bridging ('{clip_name}', {args.steps} flow steps) ===")
    mask_kf = torch.zeros((1, 1, t_lat, h_lat, w_lat), device=device)
    mask_kf[:, :, 0] = 1.0
    mask_kf[:, :, -1] = 1.0
    spec_kf = LatentConstraintSpec(
        z_anchor=z_real,  # overwritten per denoising step with DiT's z_hat_0
        w_prior=1.0,
        mask=mask_kf,
        z_obs=z_real,
        lam_mask=8.0,
        lam_temp=0.4,
    )

    kf_videos = {"Real DAVIS (GT)": real_u8}
    for method in ("repaint", "adam", "nedo"):
        res = sample_wan_guided(
            pipe,
            prompt=prompt,
            negative_prompt=neg_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            seed=42,
            method=method,
            constraint_template=spec_kf,
            nedo_opt=nedo_opt,
            nedo_iters=6,
            adam_iters=40,
        )
        flick = temporal_flicker_l1(res.video)
        print(
            f"  {method:10s} | total={res.total_sec:5.2f}s | inner_opt={res.inner_opt_ms:6.1f} ms | "
            f"mean_G={res.mean_energy:.4f} | mask_L1={res.mask_l1_err:.5f} | temp_L1={flick:.4f}"
        )
        label = {"repaint": "RePaint (Paste)", "adam": "Inner-Adam (40 it)", "nedo": "NeDO-Diff (6 it)"}[method]
        kf_videos[label] = video_tensor_to_uint8(res.video)

    save_video_comparison_strip(
        kf_videos,
        out_dir / "wan_nedo_keyframe_strip.png",
        num_frames=6,
        title=f"Wan2.1-1.3B + NeDO-Diff: Zero-Shot Keyframe Bridging ('{clip_name}')",
    )
    save_side_by_side_gif(kf_videos, out_dir / "wan_nedo_keyframe.gif", fps=8)

    # =========================================================================
    # Experiment B: Video Spatial Inpainting (Central 45% Box Masked Out)
    # =========================================================================
    print(f"\n=== Experiment B: Wan2.1 Video Inpainting ('{clip_name}', {args.steps} flow steps) ===")
    mask_inp = torch.ones((1, 1, t_lat, h_lat, w_lat), device=device)
    y0, y1 = int(h_lat * 0.28), int(h_lat * 0.72)
    x0, x1 = int(w_lat * 0.28), int(w_lat * 0.72)
    mask_inp[:, :, :, y0:y1, x0:x1] = 0.0
    spec_inp = LatentConstraintSpec(
        z_anchor=z_real,
        w_prior=1.0,
        mask=mask_inp,
        z_obs=z_real,
        lam_mask=10.0,
        lam_temp=0.4,
    )

    # Create masked visualization of input video
    masked_vis = real_u8.copy()
    masked_vis[:, y0 * 8 : y1 * 8, x0 * 8 : x1 * 8, :] = 40
    inp_videos = {"Masked Input": masked_vis, "Real DAVIS (GT)": real_u8}

    for method in ("repaint", "adam", "nedo"):
        res = sample_wan_guided(
            pipe,
            prompt=prompt,
            negative_prompt=neg_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            seed=42,
            method=method,
            constraint_template=spec_inp,
            nedo_opt=nedo_opt,
            nedo_iters=6,
            adam_iters=40,
        )
        flick = temporal_flicker_l1(res.video)
        print(
            f"  {method:10s} | total={res.total_sec:5.2f}s | inner_opt={res.inner_opt_ms:6.1f} ms | "
            f"mean_G={res.mean_energy:.4f} | mask_L1={res.mask_l1_err:.5f} | temp_L1={flick:.4f}"
        )
        label = {"repaint": "RePaint (Paste)", "adam": "Inner-Adam (40 it)", "nedo": "NeDO-Diff (6 it)"}[method]
        inp_videos[label] = video_tensor_to_uint8(res.video)

    save_video_comparison_strip(
        inp_videos,
        out_dir / "wan_nedo_inpainting_strip.png",
        num_frames=6,
        title=f"Wan2.1-1.3B + NeDO-Diff: Zero-Shot Video Inpainting ('{clip_name}')",
    )
    save_side_by_side_gif(inp_videos, out_dir / "wan_nedo_inpainting.gif", fps=8)

    print(f"\nSaved Wan2.1 + NeDO-Diff strips & animated GIFs to {out_dir}/ — hit Refresh in your browser!")


if __name__ == "__main__":
    main()
