"""Zero-Shot Native 480x832 (33f) Benchmark: NeDO-Solver vs Official Wan2.2-TI2V-5B I2V.

Evaluates 6 COMPLETELY UNSEEN DAVIS 2017 scenes (dog, bmx-trees, camel, car-roundabout,
parkour, surf) zero-shot at full native 480x832 (33 frames) — 2.8x more pixels & 2x more
frames than the 352x640 (17f) training trajectories!

Compares Official 50-step UniPC (gold standard) against 10, 8, and 6-step Official UniPC,
Euler, and our 48-channel 3D NeDO-Solver with pure on-GPU native timing (no CPU swap bias!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nedo_diff.compat import apply_diffusers_compat
apply_diffusers_compat()
from diffusers import WanImageToVideoPipeline, AutoencoderKLWan, UniPCMultistepScheduler

from nedo_diff.ode_solver import NeDOVideoODESolver
from nedo_diff.video_viz import save_video_comparison_strip, video_tensor_to_uint8
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT
from scripts.collect_wan22_i2v_trajectories import TEST_CASES
from scripts.eval_nedo_solver import compute_ssim_video, compute_sharpness, compute_temporal_l1, save_side_by_side_gif
from scripts.train_nedo_solver_wan22_i2v import WAN22_SUBGRIDS, masked_mse


@torch.no_grad()
def decode_wan22(vae, latents: torch.Tensor) -> torch.Tensor:
    z = latents.to(vae.dtype)
    mean = torch.tensor(vae.config.latents_mean, device=z.device, dtype=z.dtype).view(1, vae.config.z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=z.device, dtype=z.dtype).view(1, vae.config.z_dim, 1, 1, 1)
    z = z * std + mean
    vid = vae.decode(z, return_dict=False)[0]
    return ((vid.float() + 1.0) * 0.5).clamp(0.0, 1.0)


@torch.no_grad()
def run_wan22_unipc(tf, sched_cfg, pe, ne, z_init, cond, mask, num_steps: int, guidance_scale: float = 5.0):
    device = tf.device
    tf_dtype = tf.dtype
    sched = UniPCMultistepScheduler.from_config(sched_cfg)
    sched.set_timesteps(num_steps, device=device)

    z_t = z_init.to(device=device, dtype=torch.float32).clone()
    c_dev = cond.to(device=device, dtype=torch.float32)
    m_dev = mask.to(device=device, dtype=torch.float32)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in sched.timesteps:
        l_in = ((1.0 - m_dev) * c_dev + m_dev * z_t).to(tf_dtype)
        ts_exp = (m_dev[0, 0][:, ::2, ::2] * t).flatten().unsqueeze(0)
        with tf.cache_context("cond"):
            vc = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=pe, return_dict=False)[0].float()
        with tf.cache_context("uncond"):
            vu = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=ne, return_dict=False)[0].float()
        v_cfg = vu + guidance_scale * (vc - vu)
        z_t = sched.step(v_cfg, t, z_t, return_dict=False)[0]
    z_t = (1.0 - m_dev) * c_dev + m_dev * z_t
    torch.cuda.synchronize()
    return z_t, time.perf_counter() - t0


@torch.no_grad()
def run_wan22_euler(tf, pe, ne, z_init, cond, mask, sigmas: torch.Tensor, timesteps: torch.Tensor, guidance_scale: float = 5.0):
    device = tf.device
    tf_dtype = tf.dtype
    sig_dev = sigmas.to(device=device, dtype=torch.float32)
    z_t = z_init.to(device=device, dtype=torch.float32).clone()
    c_dev = cond.to(device=device, dtype=torch.float32)
    m_dev = mask.to(device=device, dtype=torch.float32)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(len(sig_dev) - 1):
        s0, s1 = sig_dev[k], sig_dev[k + 1]
        t = timesteps[k].to(device=device)
        l_in = ((1.0 - m_dev) * c_dev + m_dev * z_t).to(tf_dtype)
        ts_exp = (m_dev[0, 0][:, ::2, ::2] * t).flatten().unsqueeze(0)
        with tf.cache_context("cond"):
            vc = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=pe, return_dict=False)[0].float()
        with tf.cache_context("uncond"):
            vu = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=ne, return_dict=False)[0].float()
        v_cfg = vu + guidance_scale * (vc - vu)
        z_t = z_t + (s1 - s0) * v_cfg
    z_t = (1.0 - m_dev) * c_dev + m_dev * z_t
    torch.cuda.synchronize()
    return z_t, time.perf_counter() - t0


def main():
    device = "cuda:0"
    model_path = "/mnt/disk2/deflow/models/Wan2.2-TI2V-5B-Diffusers"
    davis_root = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
    out_dir = Path("/mnt/disk2/deflow/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load("/mnt/disk2/deflow/outputs/nedo_solver_wan22_i2v_ckpt.pt", map_location="cpu", weights_only=False)
    solver = NeDOVideoODESolver(**ckpt["model_kwargs"]).to(device)
    solver.load_state_dict(ckpt["model"])
    solver.eval()
    print(f"Loaded 48-ch NeDO-Solver ({solver.count_parameters():,} params)", flush=True)

    vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)

    # Pre-encode all 6 unseen test prompts on GPU, then offload text_encoder to CPU!
    pipe.text_encoder.to(device)
    prompt_cache = {}
    with torch.no_grad():
        _, neg_embeds = pipe.encode_prompt(
            prompt="placeholder", negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
            do_classifier_free_guidance=True, num_videos_per_prompt=1,
            max_sequence_length=512, device=device,
        )
        neg_embeds = neg_embeds.to(torch.bfloat16)
        for seq, prompt in TEST_CASES:
            pe, _ = pipe.encode_prompt(
                prompt=prompt, negative_prompt=None, do_classifier_free_guidance=False,
                num_videos_per_prompt=1, max_sequence_length=512, device=device,
            )
            prompt_cache[seq] = pe.to(torch.bfloat16)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    pipe.vae.to(device).eval()
    pipe.transformer.to(device).eval()
    tf = pipe.transformer
    sched_cfg = pipe.scheduler.config

    # 50-step teacher sigma & timestep grids (official flow_shift=5.0)
    s50 = UniPCMultistepScheduler.from_config(sched_cfg)
    s50.set_timesteps(50, device="cpu")
    sig50 = s50.sigmas.float().clone()
    ts50 = s50.timesteps.clone()

    height, width, num_frames = 480, 832, 33
    methods = ["UniPC_50_ref", "UniPC_10", "Euler_10", "NeDO_10", "UniPC_8", "NeDO_8", "UniPC_6", "NeDO_6"]
    agg = {m: {"sec": [], "rmse": [], "psnr": [], "ssim": [], "sharp": [], "temp": []} for m in methods}

    print(f"\n=== ZERO-SHOT NATIVE 480x832 (33f) BENCHMARK: 6 UNSEEN DAVIS SCENES ===", flush=True)
    for idx, (seq, prompt) in enumerate(TEST_CASES):
        seed = 42 if seq in ("dog", "bmx-trees") else (6000 + idx)
        img_path = davis_root / seq / "00000.jpg"
        init_img = Image.open(img_path).convert("RGB").resize((width, height), Image.BICUBIC)
        img_tensor = pipe.video_processor.preprocess(init_img, height=height, width=width).to(device, dtype=torch.float32)

        gen = torch.Generator(device=device).manual_seed(seed)
        with torch.no_grad():
            z_init, cond, mask = pipe.prepare_latents(
                image=img_tensor, batch_size=1, num_channels_latents=pipe.vae.config.z_dim,
                height=height, width=width, num_frames=num_frames,
                dtype=torch.float32, device=device, generator=gen,
            )

        pe = prompt_cache[seq]
        z_ref, t_ref = run_wan22_unipc(tf, sched_cfg, pe, neg_embeds, z_init, cond, mask, 50)
        v_ref = decode_wan22(pipe.vae, z_ref).cpu()

        runs = [("UniPC_50_ref", z_ref, t_ref, v_ref)]
        g10, g8, g6 = WAN22_SUBGRIDS["10_exact"], WAN22_SUBGRIDS["8_exact"], WAN22_SUBGRIDS["6_exact"]

        for mname, fn in [
            ("UniPC_10", lambda: run_wan22_unipc(tf, sched_cfg, pe, neg_embeds, z_init, cond, mask, 10)),
            ("Euler_10", lambda: run_wan22_euler(tf, pe, neg_embeds, z_init, cond, mask, sig50[g10], ts50[g10[:-1]])),
            ("NeDO_10",  lambda: (lambda o: (o["latent"], o["total_sec"]))(solver.sample_wan22_i2v(tf, pe, neg_embeds, z_init, cond, mask, sig50[g10], ts50[g10[:-1]]))),
            ("UniPC_8",  lambda: run_wan22_unipc(tf, sched_cfg, pe, neg_embeds, z_init, cond, mask, 8)),
            ("NeDO_8",   lambda: (lambda o: (o["latent"], o["total_sec"]))(solver.sample_wan22_i2v(tf, pe, neg_embeds, z_init, cond, mask, sig50[g8], ts50[g8[:-1]]))),
            ("UniPC_6",  lambda: run_wan22_unipc(tf, sched_cfg, pe, neg_embeds, z_init, cond, mask, 6)),
            ("NeDO_6",   lambda: (lambda o: (o["latent"], o["total_sec"]))(solver.sample_wan22_i2v(tf, pe, neg_embeds, z_init, cond, mask, sig50[g6], ts50[g6[:-1]]))),
        ]:
            z_m, dt_m = fn()
            v_m = decode_wan22(pipe.vae, z_m).cpu()
            runs.append((mname, z_m, dt_m, v_m))

        print(f"\n[Unseen Scene {idx+1}/6: {seq}] (480x832, 33f, seed={seed})", flush=True)
        rmap = {}
        for mname, z_m, dt_m, v_m in runs:
            rmse = float(torch.sqrt(masked_mse(z_m.float(), z_ref.float(), mask.float())).item())
            # Evaluate pixel PSNR/SSIM on generated frames (frames 1..32, excluding fixed Frame 0)
            mse_px = float(F.mse_loss(v_m[:, :, 1:], v_ref[:, :, 1:]).item())
            psnr = 99.0 if mse_px < 1e-10 else float(-10.0 * np.log10(mse_px))
            ssim = compute_ssim_video(v_m[:, :, 1:], v_ref[:, :, 1:])
            sharp = compute_sharpness(v_m)
            temp = compute_temporal_l1(v_m)
            agg[mname]["sec"].append(dt_m)
            agg[mname]["rmse"].append(rmse)
            agg[mname]["psnr"].append(psnr)
            agg[mname]["ssim"].append(ssim)
            agg[mname]["sharp"].append(sharp)
            agg[mname]["temp"].append(temp)
            rmap[mname] = (v_m, dt_m, rmse, psnr)
            print(f"  {mname:12s} | {dt_m:5.2f}s | lat_RMSE={rmse:.4f} | PSNR={psnr:5.2f} dB | SSIM={ssim:.4f} | sharp={sharp:6.1f}", flush=True)

        # Save publication-grade strips & 2x2 GIFs for dog, bmx-trees, and surf!
        if seq in ("dog", "bmx-trees", "surf"):
            save_video_comparison_strip(
                {
                    f"Official Wan2.2 I2V UniPC 50st ({rmap['UniPC_50_ref'][1]:.1f}s, Ref)": video_tensor_to_uint8(rmap["UniPC_50_ref"][0]),
                    f"Official Wan2.2 I2V UniPC 10st ({rmap['UniPC_10'][1]:.1f}s, {rmap['UniPC_10'][3]:.1f}dB, RMSE {rmap['UniPC_10'][2]:.2f})": video_tensor_to_uint8(rmap["UniPC_10"][0]),
                    f"NeDO-Solver Wan2.2 I2V 10st ({rmap['NeDO_10'][1]:.1f}s, {rmap['NeDO_10'][3]:.1f}dB, RMSE {rmap['NeDO_10'][2]:.2f})": video_tensor_to_uint8(rmap["NeDO_10"][0]),
                    f"Official Wan2.2 I2V UniPC 8st ({rmap['UniPC_8'][1]:.1f}s, {rmap['UniPC_8'][3]:.1f}dB, RMSE {rmap['UniPC_8'][2]:.2f})": video_tensor_to_uint8(rmap["UniPC_8"][0]),
                    f"NeDO-Solver Wan2.2 I2V 8st ({rmap['NeDO_8'][1]:.1f}s, {rmap['NeDO_8'][3]:.1f}dB, RMSE {rmap['NeDO_8'][2]:.2f})": video_tensor_to_uint8(rmap["NeDO_8"][0]),
                    f"NeDO-Solver Wan2.2 I2V 6st ({rmap['NeDO_6'][1]:.1f}s, {rmap['NeDO_6'][3]:.1f}dB, RMSE {rmap['NeDO_6'][2]:.2f})": video_tensor_to_uint8(rmap["NeDO_6"][0]),
                },
                str(out_dir / f"wan22_i2v_nedo_vs_unipc_{seq}_480p_strip.png"),
                title=f"UNSEEN Wan2.2-TI2V-5B I2V '{seq}' (Zero-Shot 480x832, 33f): 50st vs 10/8/6st NeDO-Solver",
            )
            save_side_by_side_gif(
                [
                    (f"Wan2.2 50st Official ({rmap['UniPC_50_ref'][1]:.1f}s)", rmap["UniPC_50_ref"][0]),
                    (f"Wan2.2 10st UniPC ({rmap['UniPC_10'][1]:.1f}s, {rmap['UniPC_10'][3]:.1f}dB)", rmap["UniPC_10"][0]),
                    (f"Wan2.2 10st NeDO ({rmap['NeDO_10'][1]:.1f}s, {rmap['NeDO_10'][3]:.1f}dB)", rmap["NeDO_10"][0]),
                    (f"Wan2.2 8st NeDO ({rmap['NeDO_8'][1]:.1f}s, {rmap['NeDO_8'][3]:.1f}dB)", rmap["NeDO_8"][0]),
                ],
                str(out_dir / f"wan22_i2v_nedo_vs_unipc_{seq}_480p_2x2.gif"),
                fps=12,
            )

    print("\n================ ZERO-SHOT NATIVE 480x832 (33f) SUMMARY (6 UNSEEN DAVIS SCENES) ================")
    ref_sec = float(np.mean(agg["UniPC_50_ref"]["sec"]))
    summary = {}
    for m in methods:
        s = {k: float(np.mean(v)) for k, v in agg[m].items()}
        s["speedup"] = ref_sec / max(s["sec"], 1e-6)
        summary[m] = s
        print(
            f"{m:12s} | {s['sec']:5.2f}s ({s['speedup']:4.1f}x) | "
            f"lat_RMSE={s['rmse']:.4f} | PSNR={s['psnr']:5.2f} dB | "
            f"SSIM={s['ssim']:.4f} | sharp={s['sharp']:6.1f} | tempL1={s['temp']:.4f}"
        )

    with open(out_dir / "nedo_solver_wan22_i2v_eval.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Wan2.2-TI2V-5B I2V JSON summary to {out_dir / 'nedo_solver_wan22_i2v_eval.json'}")


if __name__ == "__main__":
    main()
