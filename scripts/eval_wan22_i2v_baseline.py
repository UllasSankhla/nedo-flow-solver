"""Official Wan2.2-TI2V-5B Image-to-Video (I2V) Baseline & Step-Budget Degradation Study.

Runs native Wan2.2-TI2V-5B I2V on real DAVIS 2017 Frame-0 images (dog, bmx-trees) at
native 480x832 (33 frames) across 50, 15, 10, and 8 steps so the user can see true
publication-grade Wan I2V behavior AND exact low-step degradation before training NeDO-Solver on I2V.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nedo_diff.compat import apply_diffusers_compat
apply_diffusers_compat()
from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
from nedo_diff.video_viz import save_video_comparison_strip, video_tensor_to_uint8
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT


def main():
    device = "cuda:0"
    model_path = "/mnt/disk2/deflow/models/Wan2.2-TI2V-5B-Diffusers"
    out_dir = Path("/mnt/disk2/deflow/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Wan2.2-TI2V-5B-Diffusers (I2V) on {device}...", flush=True)
    vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_path,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload(gpu_id=0)

    davis_root = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
    cases = [
        (
            "dog",
            davis_root / "dog/00000.jpg",
            "A brown dog walking and sniffing along a grassy backyard beside a wooden fence, natural daylight, realistic handheld camera motion, sharp fur and grass details",
        ),
        (
            "bmx_trees",
            davis_root / "bmx-trees/00000.jpg",
            "A BMX cyclist riding smoothly along a sunny dirt trail surrounded by green bushes and trees, crisp tracking shot, realistic outdoor daylight video",
        ),
    ]

    height, width, num_frames = 480, 832, 33
    step_list = [50, 15, 10, 8]

    for cname, img_path, prompt in cases:
        init_img = Image.open(img_path).convert("RGB").resize((width, height), Image.BICUBIC)
        print(f"\n=== Wan2.2-TI2V-5B Official I2V [{cname}] ({height}x{width}, {num_frames}f) ===", flush=True)

        vids = {}
        ref_v = None
        for steps in step_list:
            gen = torch.Generator(device=device).manual_seed(42)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = pipe(
                    image=init_img,
                    prompt=prompt,
                    negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=5.0,
                    generator=gen,
                    output_type="pt",
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            # out.frames is [B, T, H, W, 3] in [0, 1]
            frames = out.frames
            if frames.ndim == 5 and frames.shape[-1] == 3:
                vid = frames.permute(0, 4, 1, 2, 3).float().cpu()
            else:
                vid = frames.float().cpu()

            if ref_v is None:
                ref_v = vid
                psnr_str = "ref"
            else:
                mse = float(((vid - ref_v) ** 2).mean().item())
                psnr = -10.0 * np.log10(mse + 1e-10)
                psnr_str = f"{psnr:.2f}dB"

            print(f"  {steps:2d} steps | {dt:5.2f}s | PSNR vs 50st = {psnr_str}", flush=True)
            vids[f"Wan2.2 I2V {steps}st ({dt:.1f}s, {psnr_str})"] = video_tensor_to_uint8(vid)

            if steps in (50, 10):
                import imageio.v2 as imageio
                imageio.mimsave(str(out_dir / f"wan22_i2v_{cname}_{steps}st_480p.gif"), video_tensor_to_uint8(vid), fps=12, loop=0)

        save_video_comparison_strip(
            vids,
            str(out_dir / f"wan22_i2v_{cname}_steps_480p_strip.png"),
            title=f"Official Wan2.2-TI2V-5B I2V ({cname}, 480x832, 33f): 50 -> 8 Steps",
        )
    print("\nSaved all Wan2.2-TI2V-5B I2V baselines to /mnt/disk2/deflow/outputs/")


if __name__ == "__main__":
    main()
