"""Collect exact 50-step Official Wan2.1-T2V-1.3B teacher ODE trajectories.

Saves per-clip trajectories (z_traj [51, 16, T', H', W'], v_cond [50, ...], v_uncond [50, ...])
in fp16 so NeDO-Solver can be trained on ANY sub-grid (6/8/10/12/15 steps, any shift) with
zero interpolation error and full access to both manifold velocity (v_uncond) and CFG direction
(v_cond - v_uncond).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from nedo_diff.compat import apply_diffusers_compat
apply_diffusers_compat()
from diffusers import WanPipeline, UniPCMultistepScheduler
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT


TRAIN_PROMPTS = [
    # 0-3: Animals & fur/water
    "A golden retriever dog running happily along a sunlit sandy beach with ocean waves splashing, cinematic 4k photorealistic video, sharp fur details, natural lighting",
    "A red fox walking carefully through fresh white snow in a pine forest, winter sunlight filtering through trees, wildlife documentary 4k footage",
    "A majestic bald eagle soaring above misty mountain peaks at sunrise, detailed feathers, dramatic clouds, aerial cinema shot",
    "A tabby cat sitting on a wooden windowsill watching raindrops slide down the glass, cozy warm indoor lighting, shallow depth of field",
    # 4-7: People & motion
    "A young woman in a yellow raincoat walking down a rainy Tokyo street at night with colorful neon reflections on wet asphalt, cinematic 4k",
    "A skilled chef tossing vegetables in a flaming wok inside a busy restaurant kitchen, rising steam and sparks, crisp slow motion video",
    "A skateboarder performing a smooth kickflip at a concrete skatepark during golden hour sunset, sharp motion, handheld cinema camera",
    "An elderly potter carefully shaping a wet clay vase on a spinning pottery wheel, sunlit studio, detailed textures on hands and clay",
    # 8-11: Nature, water, fire, weather
    "Powerful ocean waves crashing against dark volcanic cliffs in Iceland, white sea spray flying through the air, dramatic overcast sky, 4k",
    "A cozy campfire burning brightly at night in a forest clearing, glowing orange embers and sparks floating upward into the dark sky",
    "Sunlight streaming through a dense green rainforest canopy with a gentle waterfall flowing over mossy rocks, ultra detailed nature video",
    "Time-lapse of fluffy white cumulus clouds rolling rapidly over snow-capped Alpine mountains under a deep blue sky, crisp landscape",
    # 12-15: Vehicles & urban scenes
    "A vintage red sports car driving swiftly along a winding coastal highway beside sparkling blue sea, aerial tracking shot, cinematic sunlight",
    "A modern high-speed train gliding smoothly past cherry blossom trees in springtime Japan, drifting pink petals, bright natural daylight",
    "A yellow taxi cab driving through bustling Manhattan streets in light snow, warm headlights and city lights, realistic 4k street video",
    "A wooden sailboat cutting through calm turquoise water at sunset, golden reflections shimmering across gentle ripples, serene wide shot",
    # 16-19: Close-ups, textures, indoor
    "Fresh espresso pouring smoothly from a chrome portafilter into a clear glass cup, rich crema swirling, macro commercial studio lighting",
    "A colorful Monarch butterfly landing gently on a vibrant purple lavender flower swaying in a summer breeze, sharp macro nature footage",
    "Close-up of colorful autumn maple leaves drifting down onto a quiet forest stream with clear flowing water and smooth pebbles",
    "A violin player's hands moving swiftly across wooden strings in a warmly lit concert hall, dust motes glowing in spotlight, crisp 4k",
    # 20-23: Sports, sci-fi, architecture, animals
    "A surfer carving cleanly across the face of a glossy emerald green ocean wave, sparkling water spray, sunny action sports cinematography",
    "A futuristic silver astronaut walking slowly across red rocky Martian terrain under a dusty orange sky, cinematic sci-fi realism",
    "A herd of wild horses galloping across a misty green meadow at dawn, flying dust and hooves, telephoto wildlife cinematography",
    "Hot air balloons of bright colors rising peacefully over the rocky valleys of Cappadocia at sunrise, soft golden morning haze",
]

VAL_PROMPTS = [
    "A sleek black panther prowling quietly through dappled jungle shadows, glowing green eyes, sharp fur texture, wildlife documentary 4k",
    "A cyclist riding fast down a tree-lined autumn mountain road with golden leaves swirling behind the wheels, crisp cinematic tracking shot",
    "A barista pouring steamed milk into a ceramic latte cup creating intricate leaf latte art, overhead close-up in a cozy sunlit cafe",
    "Dramatic northern lights aurora borealis rippling in emerald green and violet ribbons over a frozen lake in Norway, crisp night photography",
]

TEST_PROMPTS = [
    "A fluffy white Samoyed dog playing joyfully in deep snow with snowflakes clinging to its fur, bright winter sun, 4k photorealistic video",
    "A classic steam locomotive chugging across a tall stone viaduct in the Scottish Highlands with thick white steam billowing, cinematic drone shot",
    "A flamenco dancer in a flowing crimson dress spinning gracefully on a cobblestone plaza at dusk, warm lantern light, sharp motion",
    "Crystal clear turquoise waves lapping gently over coral sand and seashells on a tropical beach, bright midday sun, ultra sharp 4k",
    "A hummingbird hovering mid-air drinking nectar from a bright red hibiscus flower, iridescent feathers, high-speed nature cinematography",
    "Rain falling steadily onto a quiet Parisian cafe terrace at twilight with warm glowing windows and glistening wet cobblestones, cinematic 4k",
]


def main():
    out_dir = Path("/mnt/disk2/deflow/data/wan_trajs")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0"
    print(f"Loading Wan2.1-T2V-1.3B on {device} ({torch.cuda.get_device_name(0)})...")
    pipe = WanPipeline.from_pretrained(
        "/mnt/disk2/deflow/models/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.transformer.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()

    # Exact official Wan2.1 50-step UniPC config (shift=3.0)
    num_steps = 50
    guidance_scale = 5.0
    height, width, num_frames = 320, 512, 17
    t_lat, h_lat, w_lat = (num_frames - 1) // 4 + 1, height // 8, width // 8

    base_sched = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    base_sched.set_timesteps(num_steps, device=device)
    sigmas_cpu = base_sched.sigmas.detach().cpu().float()
    timesteps_cpu = base_sched.timesteps.detach().cpu()

    # Encode negative prompt once
    with torch.no_grad():
        _, neg_embeds = pipe.encode_prompt(
            prompt="placeholder",
            negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
            do_classifier_free_guidance=True,
            num_videos_per_prompt=1,
            max_sequence_length=256,
            device=device,
        )
        neg_embeds = neg_embeds.to(torch.bfloat16)

    all_specs = (
        [("train", i, p, 1000 + i) for i, p in enumerate(TRAIN_PROMPTS)]
        + [("val", i, p, 2000 + i) for i, p in enumerate(VAL_PROMPTS)]
    )

    meta = {
        "num_steps": num_steps,
        "guidance_scale": guidance_scale,
        "flow_shift": float(pipe.scheduler.config.flow_shift),
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "sigmas": sigmas_cpu.tolist(),
        "timesteps": timesteps_cpu.tolist(),
        "train_prompts": TRAIN_PROMPTS,
        "val_prompts": VAL_PROMPTS,
        "test_prompts": TEST_PROMPTS,
        "files": [],
    }

    t_start = time.perf_counter()
    for idx_all, (split, idx, prompt, seed) in enumerate(all_specs):
        fname = f"{split}_{idx:02d}.pt"
        fpath = out_dir / fname
        meta["files"].append({"split": split, "idx": idx, "seed": seed, "prompt": prompt, "file": fname})

        if fpath.exists():
            print(f"[{idx_all+1:02d}/{len(all_specs)}] Skipping existing {fname}")
            continue

        sched = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        sched.set_timesteps(num_steps, device=device)

        with torch.no_grad():
            prompt_embeds, _ = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=None,
                do_classifier_free_guidance=False,
                num_videos_per_prompt=1,
                max_sequence_length=256,
                device=device,
            )
            prompt_embeds = prompt_embeds.to(torch.bfloat16)

        gen = torch.Generator(device=device).manual_seed(seed)
        z_t = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

        z_traj = torch.empty((num_steps + 1, 16, t_lat, h_lat, w_lat), dtype=torch.float16)
        v_cond_traj = torch.empty((num_steps, 16, t_lat, h_lat, w_lat), dtype=torch.float16)
        v_uncond_traj = torch.empty((num_steps, 16, t_lat, h_lat, w_lat), dtype=torch.float16)

        z_traj[0] = z_t[0].detach().cpu().to(torch.float16)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for step_i, t in enumerate(sched.timesteps):
                t_batch = t.expand(1)
                z_in = z_t.to(torch.bfloat16)
                vc = pipe.transformer(
                    hidden_states=z_in,
                    timestep=t_batch,
                    encoder_hidden_states=prompt_embeds,
                    return_dict=False,
                )[0].float()
                vu = pipe.transformer(
                    hidden_states=z_in,
                    timestep=t_batch,
                    encoder_hidden_states=neg_embeds,
                    return_dict=False,
                )[0].float()
                v_cfg = vu + guidance_scale * (vc - vu)

                v_cond_traj[step_i] = vc[0].cpu().to(torch.float16)
                v_uncond_traj[step_i] = vu[0].cpu().to(torch.float16)

                z_t = sched.step(v_cfg, t, z_t, return_dict=False)[0]
                z_traj[step_i + 1] = z_t[0].cpu().to(torch.float16)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.save(
            {
                "split": split,
                "idx": idx,
                "seed": seed,
                "prompt": prompt,
                "sigmas": sigmas_cpu,
                "z_traj": z_traj,
                "v_cond": v_cond_traj,
                "v_uncond": v_uncond_traj,
            },
            fpath,
        )
        elapsed = time.perf_counter() - t_start
        eta = elapsed / (idx_all + 1) * (len(all_specs) - idx_all - 1)
        print(
            f"[{idx_all+1:02d}/{len(all_specs)}] Saved {fname} | {dt:.2f}s | "
            f"z0_std={z_traj[-1].float().std().item():.3f} | elapsed={elapsed:.0f}s ETA={eta:.0f}s",
            flush=True,
        )

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done! Collected {len(all_specs)} 50-step teacher trajectories in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
