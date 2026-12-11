"""Encode DAVIS 2017 clips into normalized Wan2.1 3D causal VAE latents [N, 16, T', H', W']."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_diff.compat import apply_diffusers_compat

apply_diffusers_compat()
from diffusers import AutoencoderKLWan


def pick_best_device() -> torch.device:
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def load_clip(seq_dir: Path, num_frames: int, h: int, w: int) -> torch.Tensor:
    frames = sorted(seq_dir.glob("*.jpg"))
    if len(frames) < num_frames:
        idxs = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    else:
        idxs = np.arange(num_frames)
    arrs = []
    for i in idxs:
        bgr = cv2.imread(str(frames[i]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        arrs.append(rgb)
    # [1, 3, T, H, W] in [-1, 1] as expected by AutoencoderKLWan
    vid = torch.from_numpy(np.stack(arrs, axis=0)).permute(3, 0, 1, 2).float().unsqueeze(0)
    return vid / 127.5 - 1.0


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=str(ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"))
    parser.add_argument("--davis-dir", type=str, default=str(ROOT / "data" / "DAVIS"))
    parser.add_argument("--num-frames", type=int, default=17, help="Must be 4*k + 1 for Wan2.1 VAE")
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--max-clips", type=int, default=80)
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "wan_davis_latents.pt"))
    args = parser.parse_args()

    device = pick_best_device()
    print(f"Loading AutoencoderKLWan on {torch.cuda.get_device_name(device)}...")
    vae = AutoencoderKLWan.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.float32).to(device).eval()

    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)

    img_root = Path(args.davis_dir) / "JPEGImages" / "480p"
    seq_dirs = sorted([p for p in img_root.iterdir() if p.is_dir()])[: args.max_clips]

    latents = []
    names = []
    for idx, seq_dir in enumerate(seq_dirs):
        vid = load_clip(seq_dir, args.num_frames, args.height, args.width).to(device)
        z = vae.encode(vid).latent_dist.mode()
        z_norm = (z - latents_mean) / latents_std
        latents.append(z_norm[0].cpu().to(torch.float16))
        names.append(seq_dir.name)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(seq_dirs):
            print(f"  Encoded {idx + 1}/{len(seq_dirs)} clips | latent shape={tuple(z_norm.shape[1:])}")

    stacked = torch.stack(latents, dim=0)  # [N, 16, T', H', W']
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": stacked,
            "names": names,
            "num_frames": args.num_frames,
            "height": args.height,
            "width": args.width,
            "latents_mean": vae.config.latents_mean,
            "latents_std": vae.config.latents_std,
        },
        out_path,
    )
    print(f"Saved {stacked.shape} ({out_path.stat().st_size / 1e6:.1f} MB) to {out_path}")


if __name__ == "__main__":
    main()
