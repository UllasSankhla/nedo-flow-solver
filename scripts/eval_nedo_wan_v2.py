"""Stage 2 v2: Clean Video Inpainting (Spatial Seam) + NeDO-Flow v4 -> NeDO-Diff Motion Guidance."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
import torch.nn.functional as F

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
from nedo_flow.energy import VariationalFlowEnergy
from nedo_flow.projections import diffeomorphic_truncate
from nedo_flow.unet_model import NeDOUNetOptimizer
from nedo_flow.viz import flow_to_rgb


def pick_best_device() -> torch.device:
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def temporal_flicker_l1(vid: torch.Tensor) -> float:
    return float((vid[:, :, 1:] - vid[:, :, :-1]).abs().mean().item())


@torch.no_grad()
def extract_latent_flow_with_nedo_flow(
    vid: torch.Tensor,
    flow_model: NeDOUNetOptimizer,
    flow_energy: VariationalFlowEnergy,
    t_lat: int,
    h_lat: int,
    w_lat: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Use our trained NeDO-Flow v4 + Interleaved DAT to extract fold-over-free motion fields
    aligned to Wan2.1's 4x temporal / 8x spatial latent grid: returns flow_lat [1, T'-1, 2, H', W'].
    """
    _, _, num_frames, h_px, w_px = vid.shape
    proj_fn = lambda u, du: diffeomorphic_truncate(u, du, min_det=0.05)
    frame_idxs = [min(k * 4, num_frames - 1) for k in range(t_lat)]

    lat_flows = []
    px_flows = []
    for k in range(t_lat - 1):
        f0 = vid[:, :, frame_idxs[k]]      # [1, 3, H, W] in [0, 1]
        f1 = vid[:, :, frame_idxs[k + 1]]  # [1, 3, H, W] in [0, 1]
        tr = flow_model.solve_pyramid(
            flow_energy,
            f0,
            f1,
            num_levels=5,
            iters_per_level=(10, 8, 6, 4, 2),
            init_scale=(1.8, 1.5, 1.2, 0.9, 0.6),
            lam_smooth=0.08,
            projection_fn=proj_fn,
        )
        px_flows.append(tr.flow)  # [1, 2, H, W]
        # Downsample pixel flow -> latent grid units (divide by spatial compression factor 8)
        fl_lat = F.interpolate(tr.flow, size=(h_lat, w_lat), mode="bilinear", align_corners=True)
        fl_lat = torch.stack(
            [fl_lat[:, 0] * (w_lat / w_px), fl_lat[:, 1] * (h_lat / h_px)], dim=1
        )
        lat_flows.append(fl_lat)

    return torch.stack(lat_flows, dim=1), px_flows  # [1, T'-1, 2, H', W']


def motion_alignment_epe(px_flows_gen: list[torch.Tensor], px_flows_target: list[torch.Tensor]) -> float:
    errs = [torch.linalg.norm(g - t, dim=1).mean().item() for g, t in zip(px_flows_gen, px_flows_target)]
    return float(sum(errs) / max(len(errs), 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=str(ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"))
    parser.add_argument("--opt-ckpt", type=str, default=str(ROOT / "outputs" / "nedo_wan_opt_ckpt.pt"))
    parser.add_argument("--flow-ckpt", type=str, default=str(ROOT / "outputs" / "nedo_flow_v4_ckpt.pt"))
    parser.add_argument("--latents", type=str, default=str(ROOT / "data" / "wan_davis_latents.pt"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--nedo-iters", type=int, default=12)
    parser.add_argument("--tag", type=str, default="v4_12it")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    device = pick_best_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load BOTH tiny unsupervised NeDO optimizers (171K NeDO-Flow v4 + 93K NeDO-Diff 3D)
    flow_ckpt = torch.load(args.flow_ckpt, map_location=device, weights_only=True)
    flow_model = NeDOUNetOptimizer(**flow_ckpt["config"]).to(device).eval()
    flow_model.load_state_dict(flow_ckpt["model_state"])
    flow_energy = VariationalFlowEnergy(lam_smooth=0.08, alpha_grad=0.5)

    opt_ckpt = torch.load(args.opt_ckpt, map_location=device, weights_only=True)
    nedo_opt = NeDOVideoOptimizer(**opt_ckpt["config"]).to(device).eval()
    nedo_opt.load_state_dict(opt_ckpt["model_state"])
    print(
        f"Loaded NeDO-Flow v4 ({flow_model.num_parameters():,} params) + "
        f"NeDO-Diff 3D ({nedo_opt.num_parameters():,} params) on {torch.cuda.get_device_name(device)}"
    )

    # 2) Load frozen Wan2.1-T2V-1.3B
    vae = AutoencoderKLWan.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model_dir, vae=vae, torch_dtype=torch.bfloat16)
    pipe.to(device)
    pipe.vae.to(dtype=torch.float32)
    pipe.transformer.eval()
    pipe.vae.eval()

    pack = torch.load(args.latents, map_location="cpu", weights_only=True)
    names = pack["names"]
    height, width, num_frames = int(pack["height"]), int(pack["width"]), int(pack["num_frames"])

    # =========================================================================
    # Experiment 1: Annealed First-to-Last Keyframe Bridging ('soccerball')
    # =========================================================================
    idx_inp = names.index("soccerball")
    z_inp = pack["latents"][idx_inp : idx_inp + 1].float().to(device)
    real_inp = decode_wan_latent(pipe.vae, z_inp)
    real_inp_u8 = video_tensor_to_uint8(real_inp)
    _, _, t_lat, h_lat, w_lat = z_inp.shape

    print(f"\n=== Experiment 1: Annealed Keyframe Bridging ('soccerball', nedo_iters={args.nedo_iters}) ===")
    mask_kf = torch.zeros((1, 1, t_lat, h_lat, w_lat), device=device)
    mask_kf[:, :, 0] = 1.0
    mask_kf[:, :, -1] = 1.0

    spec_kf = LatentConstraintSpec(
        z_anchor=z_inp,
        w_prior=1.0,
        mask=mask_kf,
        z_obs=z_inp,
        lam_mask=10.0,
        lam_temp=0.6,
        lam_spatial=0.0,
    )
    prompt_kf = (
        "A soccer ball rolling across green grass behind a wooden post and tree trunk in front of a wire mesh fence "
        "in a backyard, steady camera, natural daylight, sharp realistic video"
    )
    neg_prompt = "giant ball, stadium, blurry, flickering, seam, artifacts, distorted"

    kf_videos = {"Real DAVIS (GT)": real_inp_u8}

    for method in ("repaint", "adam", "nedo"):
        res = sample_wan_guided(
            pipe,
            prompt=prompt_kf,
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
            nedo_iters=args.nedo_iters,
            adam_iters=40,
            guidance_stop_frac=1.0,
        )
        print(
            f"  {method:10s} | total={res.total_sec:5.2f}s | inner_opt={res.inner_opt_ms:6.1f} ms | "
            f"mean_G={res.mean_energy:.4f} | mask_L1={res.mask_l1_err:.5f} | temp_L1={temporal_flicker_l1(res.video):.4f}"
        )
        label = {"repaint": "RePaint (Paste)", "adam": "Inner-Adam (40 it)", "nedo": f"NeDO-Diff ({args.nedo_iters} it)"}[method]
        kf_videos[label] = video_tensor_to_uint8(res.video)

    save_video_comparison_strip(
        kf_videos,
        out_dir / f"wan_nedo_{args.tag}_keyframe_strip.png",
        num_frames=6,
        title=f"Wan2.1-1.3B + NeDO-Diff ({args.tag}): Annealed Keyframe Bridging ('soccerball')",
    )
    save_side_by_side_gif(kf_videos, out_dir / f"wan_nedo_{args.tag}_keyframe.gif", fps=8)

    # =========================================================================
    # Experiment 2: Coupled NeDO-Flow v4 -> NeDO-Diff Motion-Guided Video Generation
    #               (ONLY Frame 0 + NeDO-Flow Motion Field — NO final keyframe!)
    # =========================================================================
    idx_mot = names.index("snowboard")
    z_mot = pack["latents"][idx_mot : idx_mot + 1].float().to(device)
    real_mot = decode_wan_latent(pipe.vae, z_mot)
    real_mot_u8 = video_tensor_to_uint8(real_mot)

    print(f"\n=== Experiment 2: NeDO-Flow v4 -> NeDO-Diff Motion-Guided Generation ('snowboard', Frame 0 + Flow) ===")
    flow_lat_target, px_flows_target = extract_latent_flow_with_nedo_flow(
        real_mot, flow_model, flow_energy, t_lat, h_lat, w_lat
    )
    mean_px_speed = sum(torch.linalg.norm(f, dim=1).mean().item() for f in px_flows_target) / len(px_flows_target)
    print(f"  Extracted NeDO-Flow v4 target motion: shape={tuple(flow_lat_target.shape)}, mean 4-frame speed={mean_px_speed:.2f} px")

    # ONLY Frame 0 is anchored; frames 1..16 are steered purely by Wan2.1 + NeDO-Flow warp energy!
    mask_f0 = torch.zeros((1, 1, t_lat, h_lat, w_lat), device=device)
    mask_f0[:, :, 0] = 1.0

    spec_mot = LatentConstraintSpec(
        z_anchor=z_mot,
        w_prior=1.0,
        mask=mask_f0,
        z_obs=z_mot,
        lam_mask=12.0,
        flow_lat=flow_lat_target,
        lam_temp=1.8,
        lam_spatial=0.0,
    )
    prompt_mot = (
        "A snowboarder carving swiftly down a snowy mountain slope, dynamic tracking shot, "
        "crisp winter daylight, photorealistic action video"
    )

    mot_videos = {"Real DAVIS (Target Motion)": real_mot_u8}
    for method in ("repaint", "adam", "nedo"):
        res = sample_wan_guided(
            pipe,
            prompt=prompt_mot,
            negative_prompt="blurry, flickering, static, jitter, distorted, artifacts",
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            seed=42,
            method=method,
            constraint_template=spec_mot,
            nedo_opt=nedo_opt,
            nedo_iters=args.nedo_iters,
            adam_iters=40,
            guidance_stop_frac=1.0,
        )
        # Measure how faithfully the generated video followed the target NeDO-Flow motion!
        _, px_flows_gen = extract_latent_flow_with_nedo_flow(
            res.video, flow_model, flow_energy, t_lat, h_lat, w_lat
        )
        mot_epe = motion_alignment_epe(px_flows_gen, px_flows_target)
        print(
            f"  {method:10s} | total={res.total_sec:5.2f}s | inner_opt={res.inner_opt_ms:6.1f} ms | "
            f"mean_G={res.mean_energy:.4f} | mask_L1={res.mask_l1_err:.5f} | "
            f"Motion_EPE={mot_epe:5.2f} px | temp_L1={temporal_flicker_l1(res.video):.4f}"
        )
        label = {
            "repaint": "Frame0 Only (No Flow)",
            "adam": "Adam + NeDO-Flow (40 it)",
            "nedo": f"NeDO-Diff + NeDO-Flow ({args.nedo_iters} it)",
        }[method]
        mot_videos[label] = video_tensor_to_uint8(res.video)

    save_video_comparison_strip(
        mot_videos,
        out_dir / f"wan_nedo_{args.tag}_motion_guided_strip.png",
        num_frames=6,
        title=f"Wan2.1-1.3B + Coupled NeDO-Flow -> NeDO-Diff ({args.tag}): Annealed Motion-Guided Generation ('snowboard')",
    )
    save_side_by_side_gif(mot_videos, out_dir / f"wan_nedo_{args.tag}_motion_guided.gif", fps=8)

    print(f"\nSaved v2 inpainting & NeDO-Flow motion-guided visuals to {out_dir}/ — hit Refresh in your browser!")


if __name__ == "__main__":
    main()
