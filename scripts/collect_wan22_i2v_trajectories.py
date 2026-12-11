"""Collect exact 50-step Official Wan2.2-TI2V-5B Image-to-Video (I2V) teacher trajectories.

Uses 20 diverse DAVIS 2017 training Frame-0 images + 4 validation Frame-0 images at
352x640 (17 frames, latent [48, 5, 22, 40]), keeping 6 scenes (dog, bmx-trees, camel,
car-roundabout, parkour, surf) strictly unseen for zero-shot native 480x832 (33f) testing!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from PIL import Image

from nedo_diff.compat import apply_diffusers_compat
apply_diffusers_compat()
from diffusers import WanImageToVideoPipeline, AutoencoderKLWan, UniPCMultistepScheduler
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT


TRAIN_CASES = [
    ("bear", "A large brown bear walking steadily across dark rocky boulders in a forest, natural daylight, realistic wildlife video"),
    ("blackswan", "A graceful black swan gliding smoothly across calm shimmering lake water with gentle ripples, crisp nature video"),
    ("boat", "A motorboat cruising swiftly across choppy blue ocean water leaving a white foamy wake, sunny aerial video"),
    ("breakdance", "A street breakdancer spinning dynamically on a stone plaza surrounded by watching spectators, crisp daylight action video"),
    ("bus", "A city bus driving smoothly down a wide urban avenue past trees and parked cars, realistic daytime street video"),
    ("car-turn", "A silver car rounding a curved paved mountain road beside green hills, smooth tracking camera, natural daylight"),
    ("classic-car", "A vintage classic car driving steadily along a tree-lined street in warm daylight, crisp realistic video"),
    ("cows", "Brown and white cows walking slowly across a lush green pasture in bright daylight, realistic rural footage"),
    ("dance-twirl", "A dancer in colorful attire twirling gracefully outdoors in a sunny square, fluid flowing fabric motion, crisp 4k"),
    ("drift-straight", "A sports car drifting rapidly down a paved track with thick white tire smoke billowing behind, sharp action video"),
    ("elephant", "A massive gray elephant walking calmly through dusty terrain flapping its ears, crisp wildlife documentary footage"),
    ("flamingo", "Pink flamingos wading delicately through shallow reflective water in warm natural light, sharp wildlife video"),
    ("goat", "A mountain goat stepping carefully over rugged stone ledges, crisp outdoor wildlife footage, natural sunlight"),
    ("horsejump-high", "A brown horse and rider leaping cleanly over a tall equestrian obstacle in an outdoor arena, sharp sports video"),
    ("kite-surf", "A kitesurfer carving fast across turquoise waves throwing bright ocean spray into the air, crisp action sports video"),
    ("mallard-water", "A colorful mallard duck swimming gently through clear sunlit pond water with crisp surface reflections"),
    ("motocross-jump", "A motocross rider soaring mid-air over a dirt ramp against a bright sky, sharp outdoor action cinematography"),
    ("paragliding", "A colorful paraglider soaring peacefully above green hills and valleys in clear daylight, smooth aerial footage"),
    ("rhino", "A heavy rhinoceros walking steadily across dry savanna grass in warm sunlight, realistic wildlife footage"),
    ("train", "A commuter train traveling swiftly along steel railway tracks past trees and buildings, crisp realistic daytime video"),
]

VAL_CASES = [
    ("gold-fish", "Bright orange goldfish swimming gracefully through clear aquatic plants in a sunlit pond, sharp nature video"),
    ("hike", "A hiker walking steadily up a scenic rocky mountain trail surrounded by alpine peaks, natural daylight video"),
    ("rollerblade", "A rollerblader skating smoothly along a paved urban pathway, fluid motion, crisp natural daylight footage"),
    ("skate-park", "A skateboarder riding swiftly up and across a concrete skatepark bowl, crisp handheld sports cinematography"),
]

TEST_CASES = [
    ("dog", "A brown dog walking and sniffing along a grassy backyard beside a wooden fence, natural daylight, realistic handheld camera motion, sharp fur and grass details"),
    ("bmx-trees", "A BMX cyclist riding smoothly along a sunny dirt trail surrounded by green bushes and trees, crisp tracking shot, realistic outdoor daylight video"),
    ("camel", "A desert camel walking steadily past stone walls and sand in bright sunlight, realistic wildlife video"),
    ("car-roundabout", "A dark car driving smoothly around a busy European city roundabout past historic buildings, realistic daytime video"),
    ("parkour", "An athletic parkour runner vaulting swiftly over concrete urban walls, dynamic handheld tracking shot, crisp daylight"),
    ("surf", "A surfer riding cleanly across a rolling blue ocean wave with sparkling white sea spray, sharp action sports video"),
]


def main():
    device = "cuda:0"
    model_path = "/mnt/disk2/deflow/models/Wan2.2-TI2V-5B-Diffusers"
    davis_root = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
    out_dir = Path("/mnt/disk2/deflow/data/wan22_i2v_trajs")
    out_dir.mkdir(parents=True, exist_ok=True)

    height, width, num_frames = 352, 640, 17
    num_steps = 50
    guidance_scale = 5.0

    print(f"Loading Wan2.2-TI2V-5B-Diffusers on {device} ({torch.cuda.get_device_name(0)})...", flush=True)
    vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)

    all_specs = (
        [("train", i, seq, prompt, 3000 + i) for i, (seq, prompt) in enumerate(TRAIN_CASES)]
        + [("val", i, seq, prompt, 4000 + i) for i, (seq, prompt) in enumerate(VAL_CASES)]
    )

    # 1. Encode all text prompts on GPU, then offload 11.4 GB text encoder to CPU permanently!
    print("Pre-encoding text prompts...", flush=True)
    pipe.text_encoder.to(device)
    prompt_cache = {}
    with torch.no_grad():
        _, neg_embeds = pipe.encode_prompt(
            prompt="placeholder",
            negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
            do_classifier_free_guidance=True,
            num_videos_per_prompt=1,
            max_sequence_length=512,
            device=device,
        )
        neg_embeds = neg_embeds.to(torch.bfloat16)
        for _, _, seq, prompt, _ in all_specs:
            pe, _ = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=None,
                do_classifier_free_guidance=False,
                num_videos_per_prompt=1,
                max_sequence_length=512,
                device=device,
            )
            prompt_cache[seq] = pe.to(torch.bfloat16)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    # 2. Keep VAE + Transformer resident on RTX 5090 (only ~12.8 GB VRAM!)
    pipe.vae.to(device)
    pipe.transformer.to(device)
    pipe.vae.eval()
    pipe.transformer.eval()

    base_sched = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    base_sched.set_timesteps(num_steps, device=device)
    sigmas_cpu = base_sched.sigmas.detach().cpu().float()
    timesteps_cpu = base_sched.timesteps.detach().cpu()

    meta = {
        "model": "Wan2.2-TI2V-5B-Diffusers",
        "num_steps": num_steps,
        "flow_shift": float(pipe.scheduler.config.flow_shift),
        "guidance_scale": guidance_scale,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "z_dim": int(pipe.vae.config.z_dim),
        "sigmas": sigmas_cpu.tolist(),
        "timesteps": timesteps_cpu.tolist(),
        "train_cases": TRAIN_CASES,
        "val_cases": VAL_CASES,
        "test_cases": TEST_CASES,
    }

    t_start = time.perf_counter()
    for idx_all, (split, idx, seq, prompt, seed) in enumerate(all_specs):
        fname = f"{split}_{idx:02d}_{seq}.pt"
        fpath = out_dir / fname
        if fpath.exists():
            print(f"[{idx_all+1:02d}/{len(all_specs)}] Skipping existing {fname}")
            continue

        img_path = davis_root / seq / "00000.jpg"
        init_img = Image.open(img_path).convert("RGB").resize((width, height), Image.BICUBIC)
        img_tensor = pipe.video_processor.preprocess(init_img, height=height, width=width).to(device, dtype=torch.float32)

        gen = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            z_t, condition, first_frame_mask = pipe.prepare_latents(
                image=img_tensor,
                batch_size=1,
                num_channels_latents=pipe.vae.config.z_dim,
                height=height,
                width=width,
                num_frames=num_frames,
                dtype=torch.float32,
                device=device,
                generator=gen,
            )

        sched = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        sched.set_timesteps(num_steps, device=device)
        pe = prompt_cache[seq]

        _, C, T_l, H_l, W_l = z_t.shape
        z_traj = torch.empty((num_steps + 1, C, T_l, H_l, W_l), dtype=torch.float16)
        v_cond_traj = torch.empty((num_steps, C, T_l, H_l, W_l), dtype=torch.float16)
        v_uncond_traj = torch.empty((num_steps, C, T_l, H_l, W_l), dtype=torch.float16)

        z_vis = (1.0 - first_frame_mask) * condition + first_frame_mask * z_t
        z_traj[0] = z_vis[0].cpu().to(torch.float16)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for step_i, t in enumerate(sched.timesteps):
                latent_model_input = ((1.0 - first_frame_mask) * condition + first_frame_mask * z_t).to(torch.bfloat16)
                temp_ts = (first_frame_mask[0, 0][:, ::2, ::2] * t).flatten()
                ts_expand = temp_ts.unsqueeze(0).expand(1, -1)

                with pipe.transformer.cache_context("cond"):
                    vc = pipe.transformer(
                        hidden_states=latent_model_input,
                        timestep=ts_expand,
                        encoder_hidden_states=pe,
                        return_dict=False,
                    )[0].float()
                with pipe.transformer.cache_context("uncond"):
                    vu = pipe.transformer(
                        hidden_states=latent_model_input,
                        timestep=ts_expand,
                        encoder_hidden_states=neg_embeds,
                        return_dict=False,
                    )[0].float()

                v_cfg = vu + guidance_scale * (vc - vu)
                v_cond_traj[step_i] = vc[0].cpu().to(torch.float16)
                v_uncond_traj[step_i] = vu[0].cpu().to(torch.float16)

                z_t = sched.step(v_cfg, t, z_t, return_dict=False)[0]
                z_vis = (1.0 - first_frame_mask) * condition + first_frame_mask * z_t
                z_traj[step_i + 1] = z_vis[0].cpu().to(torch.float16)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.save(
            {
                "split": split,
                "idx": idx,
                "seq": seq,
                "seed": seed,
                "prompt": prompt,
                "sigmas": sigmas_cpu,
                "timesteps": timesteps_cpu,
                "condition": condition[0].cpu().to(torch.float16),
                "first_frame_mask": first_frame_mask[0].cpu().to(torch.float16),
                "z_traj": z_traj,
                "v_cond": v_cond_traj,
                "v_uncond": v_uncond_traj,
            },
            fpath,
        )
        elapsed = time.perf_counter() - t_start
        eta = elapsed / (idx_all + 1) * (len(all_specs) - idx_all - 1)
        print(
            f"[{idx_all+1:02d}/{len(all_specs)}] Saved {fname:28s} | {dt:5.2f}s | "
            f"z0_std={z_traj[-1].float().std().item():.3f} | elapsed={elapsed:.0f}s ETA={eta:.0f}s",
            flush=True,
        )

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done! Collected {len(all_specs)} 50-step Wan2.2-TI2V-5B I2V trajectories in {time.perf_counter()-t_start:.1f}s.")


if __name__ == "__main__":
    main()
