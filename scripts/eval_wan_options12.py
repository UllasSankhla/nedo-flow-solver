"""Options 1 & 2: Crisp Official-UniPC Motion-Guided Generation + Zero-Shot Motion Transfer."""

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
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT, decode_wan_latent, sample_wan_guided
from nedo_flow.energy import VariationalFlowEnergy
from nedo_flow.projections import diffeomorphic_truncate
from nedo_flow.unet_model import NeDOUNetOptimizer


def pick_best_device() -> torch.device:
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def temporal_flicker_l1(vid: torch.Tensor) -> float:
    return float((vid[:, :, 1:] - vid[:, :, :-1]).abs().mean().item())


def sharpness_laplacian_var(vid: torch.Tensor) -> float:
    """Mean spatial Laplacian variance (higher = sharper textures, directly measures blur)."""
    gray = vid.mean(dim=1, keepdim=True)  # [1, 1, T, H, W]
    b, _, t, h, w = gray.shape
    g2d = gray.permute(0, 2, 1, 3, 4).reshape(b * t, 1, h, w)
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=vid.device).view(1, 1, 3, 3)
    lap = F.conv2d(g2d, k, padding=1)
    return float(lap.var().item() * 1000.0)


@torch.no_grad()
def extract_latent_flow(
    vid: torch.Tensor,
    flow_model: NeDOUNetOptimizer,
    flow_energy: VariationalFlowEnergy,
    t_lat: int,
    h_lat: int,
    w_lat: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    _, _, num_frames, h_px, w_px = vid.shape
    proj_fn = lambda u, du: diffeomorphic_truncate(u, du, min_det=0.05)
    frame_idxs = [min(k * 4, num_frames - 1) for k in range(t_lat)]

    lat_flows, px_flows = [], []
    for k in range(t_lat - 1):
        tr = flow_model.solve_pyramid(
            flow_energy,
            vid[:, :, frame_idxs[k]],
            vid[:, :, frame_idxs[k + 1]],
            num_levels=5,
            iters_per_level=(10, 8, 6, 4, 2),
            init_scale=(1.8, 1.5, 1.2, 0.9, 0.6),
            lam_smooth=0.08,
            projection_fn=proj_fn,
        )
        px_flows.append(tr.flow)
        fl = F.interpolate(tr.flow, size=(h_lat, w_lat), mode="bilinear", align_corners=True)
        fl = torch.stack([fl[:, 0] * (w_lat / w_px), fl[:, 1] * (h_lat / h_px)], dim=1)
        lat_flows.append(fl)
    return torch.stack(lat_flows, dim=1), px_flows


def motion_epe(gen_flows: list[torch.Tensor], tgt_flows: list[torch.Tensor]) -> float:
    return float(sum(torch.linalg.norm(g - t, dim=1).mean().item() for g, t in zip(gen_flows, tgt_flows)) / len(tgt_flows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=str(ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"))
    parser.add_argument("--opt-ckpt", type=str, default=str(ROOT / "outputs" / "nedo_wan_flow_aligned_ckpt.pt"))
    parser.add_argument("--flow-ckpt", type=str, default=str(ROOT / "outputs" / "nedo_flow_v4_ckpt.pt"))
    parser.add_argument("--latents", type=str, default=str(ROOT / "data" / "wan_davis_latents.pt"))
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--nedo-iters", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    device = pick_best_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    flow_ckpt = torch.load(args.flow_ckpt, map_location=device, weights_only=True)
    flow_model = NeDOUNetOptimizer(**flow_ckpt["config"]).to(device).eval()
    flow_model.load_state_dict(flow_ckpt["model_state"])
    flow_energy = VariationalFlowEnergy(lam_smooth=0.08, alpha_grad=0.5)

    opt_ckpt = torch.load(args.opt_ckpt, map_location=device, weights_only=True)
    nedo_opt = NeDOVideoOptimizer(**opt_ckpt["config"]).to(device).eval()
    nedo_opt.load_state_dict(opt_ckpt["model_state"])
    print(f"Loaded Flow-Aligned NeDOVideoOptimizer ({nedo_opt.num_parameters():,} params)")

    vae = AutoencoderKLWan.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model_dir, vae=vae, torch_dtype=torch.bfloat16).to(device)
    pipe.vae.to(dtype=torch.float32)
    pipe.transformer.eval()
    pipe.vae.eval()

    pack = torch.load(args.latents, map_location="cpu", weights_only=True)
    names = pack["names"]
    height, width, num_frames = int(pack["height"]), int(pack["width"]), int(pack["num_frames"])

    idx_sb = names.index("snowboard")
    z_sb = pack["latents"][idx_sb : idx_sb + 1].float().to(device)
    real_sb = decode_wan_latent(pipe.vae, z_sb)
    real_sb_u8 = video_tensor_to_uint8(real_sb)
    _, _, t_lat, h_lat, w_lat = z_sb.shape

    flow_lat_sb, px_flows_sb = extract_latent_flow(real_sb, flow_model, flow_energy, t_lat, h_lat, w_lat)
    print(f"Real DAVIS 'snowboard' sharpness={sharpness_laplacian_var(real_sb):.3f}")

    # =========================================================================
    # Option 1: Crisp Official-UniPC Motion-Guided Generation vs Official Wan2.1
    # =========================================================================
    print(f"\n=== Option 1: Official UniPC + Coarse-Warp Flow-Aligned NeDO ('snowboard', {args.steps} steps) ===")
    prompt_sb = (
        "A snowboarder in a black jacket carving down a snowy rocky mountain slope, "
        "dynamic tracking camera shot, crisp winter daylight, photorealistic video"
    )
    mask_f0 = torch.zeros((1, 1, t_lat, h_lat, w_lat), device=device)
    mask_f0[:, :, 0] = 1.0
    spec_opt1 = LatentConstraintSpec(
        z_anchor=z_sb,
        w_prior=1.0,
        mask=mask_f0,
        z_obs=z_sb,
        lam_mask=10.0,
        flow_lat=flow_lat_sb,
        lam_temp=1.2,
        coarse_warp_pool=2,
    )

    opt1_videos = {"Real DAVIS Target": real_sb_u8}
    for method, label in [
        ("unconstrained", "Official Wan2.1 UniPC (No Guide)"),
        ("adam", "UniPC + Adam + Flow (40 it)"),
        ("nedo", f"UniPC + Flow-NeDO ({args.nedo_iters} it)"),
    ]:
        res = sample_wan_guided(
            pipe,
            prompt=prompt_sb,
            negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            seed=42,
            method=method,
            constraint_template=None if method == "unconstrained" else spec_opt1,
            nedo_opt=nedo_opt,
            nedo_iters=args.nedo_iters,
            adam_iters=40,
            reg_anneal_start=0.25,
            reg_anneal_end=0.58,
            mask_stop_frac=0.80,
        )
        _, gen_flows = extract_latent_flow(res.video, flow_model, flow_energy, t_lat, h_lat, w_lat)
        mepe = motion_epe(gen_flows, px_flows_sb)
        sharp = sharpness_laplacian_var(res.video)
        print(
            f"  {label:34s} | total={res.total_sec:5.2f}s | inner={res.inner_opt_ms:6.1f} ms | "
            f"G={res.mean_energy:.4f} | Motion_EPE={mepe:5.2f} px | Sharp={sharp:.3f}"
        )
        opt1_videos[label] = video_tensor_to_uint8(res.video)

    save_video_comparison_strip(
        opt1_videos,
        out_dir / "opt1_unipc_flow_aligned_strip.png",
        num_frames=6,
        title="Option 1: Official Wan2.1 UniPC vs Flow-Aligned NeDO-Diff (Coarse-Warp + Early Annealing)",
    )
    save_side_by_side_gif(opt1_videos, out_dir / "opt1_unipc_flow_aligned.gif", fps=8)

    # =========================================================================
    # Option 2: Zero-Shot Video-to-Video Motion Transfer (NO Frame 0 Mask!)
    # =========================================================================
    print(f"\n=== Option 2: Zero-Shot Motion Transfer (Snowboard Motion -> Robot on Desert Dunes, NO Frame 0) ===")
    prompt_robot = (
        "A sleek white futuristic humanoid robot snowboarding swiftly down glowing golden desert sand dunes "
        "at sunset, dynamic tracking shot, flying sand spray, crisp cinematic photorealistic film"
    )
    spec_opt2 = LatentConstraintSpec(
        z_anchor=z_sb,
        w_prior=1.0,
        mask=None,
        z_obs=None,
        lam_mask=0.0,
        flow_lat=flow_lat_sb,
        lam_temp=1.4,
        coarse_warp_pool=2,
    )

    opt2_videos = {"Source Motion ('snowboard')": real_sb_u8}
    for method, label in [
        ("unconstrained", "Official Wan2.1 UniPC (No Motion)"),
        ("nedo", f"NeDO Motion Transfer ({args.nedo_iters} it)"),
    ]:
        res = sample_wan_guided(
            pipe,
            prompt=prompt_robot,
            negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            seed=42,
            method=method,
            constraint_template=None if method == "unconstrained" else spec_opt2,
            nedo_opt=nedo_opt,
            nedo_iters=args.nedo_iters,
            reg_anneal_start=0.25,
            reg_anneal_end=0.55,
            mask_stop_frac=0.0,
        )
        _, gen_flows = extract_latent_flow(res.video, flow_model, flow_energy, t_lat, h_lat, w_lat)
        mepe = motion_epe(gen_flows, px_flows_sb)
        sharp = sharpness_laplacian_var(res.video)
        print(
            f"  {label:36s} | total={res.total_sec:5.2f}s | inner={res.inner_opt_ms:6.1f} ms | "
            f"G={res.mean_energy:.4f} | Motion_EPE={mepe:5.2f} px | Sharp={sharp:.3f}"
        )
        opt2_videos[label] = video_tensor_to_uint8(res.video)

    save_video_comparison_strip(
        opt2_videos,
        out_dir / "opt2_motion_transfer_strip.png",
        num_frames=6,
        title="Option 2: Zero-Shot Motion Transfer (Real Snowboard Flow -> Robot on Sand Dunes, Official UniPC)",
    )
    save_side_by_side_gif(opt2_videos, out_dir / "opt2_motion_transfer.gif", fps=8)

    print(f"\nSaved Option 1 & Option 2 visuals to {out_dir}/ — hit Refresh in your browser!")


if __name__ == "__main__":
    main()
