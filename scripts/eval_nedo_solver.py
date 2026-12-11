"""Comprehensive Benchmark: NeDO-Solver (8 & 10 steps) vs Official Wan2.1 UniPC & Euler.

Evaluates:
  1. 6 UNSEEN test prompts at 320x512 (17f): Latent RMSE, Pixel PSNR, SSIM, Sharpness,
     Temporal Stability, Wall-Clock Time & Speedup vs 50-step Official Wan2.1 Teacher.
  2. ZERO-SHOT Native 480x832 (33f) generalization (2.4x pixels, 2x frames — never seen in training!)
     on unseen prompts, saving high-resolution filmstrips & animated GIFs to outputs/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from nedo_diff.compat import apply_diffusers_compat
apply_diffusers_compat()
from diffusers import WanPipeline, UniPCMultistepScheduler

from nedo_diff.ode_solver import NeDOVideoODESolver, TEACHER_SUBGRIDS, make_flow_sigmas
from nedo_diff.video_viz import save_video_comparison_strip, video_tensor_to_uint8
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT, decode_wan_latent


TEST_PROMPTS = [
    "A fluffy white Samoyed dog playing joyfully in deep snow with snowflakes clinging to its fur, bright winter sun, 4k photorealistic video",
    "A classic steam locomotive chugging across a tall stone viaduct in the Scottish Highlands with thick white steam billowing, cinematic drone shot",
    "A flamenco dancer in a flowing crimson dress spinning gracefully on a cobblestone plaza at dusk, warm lantern light, sharp motion",
    "Crystal clear turquoise waves lapping gently over coral sand and seashells on a tropical beach, bright midday sun, ultra sharp 4k",
    "A hummingbird hovering mid-air drinking nectar from a bright red hibiscus flower, iridescent feathers, high-speed nature cinematography",
    "Rain falling steadily onto a quiet Parisian cafe terrace at twilight with warm glowing windows and glistening wet cobblestones, cinematic 4k",
]


def compute_ssim_video(vid_a: torch.Tensor, vid_b: torch.Tensor) -> float:
    """Fast mean spatial SSIM over [1, 3, T, H, W] videos in [0, 1]."""
    a = vid_a[0].permute(1, 0, 2, 3)  # [T, 3, H, W]
    b = vid_b[0].permute(1, 0, 2, 3)
    mu_a = F.avg_pool2d(a, 7, 1, 3)
    mu_b = F.avg_pool2d(b, 7, 1, 3)
    sig_a = F.avg_pool2d(a * a, 7, 1, 3) - mu_a * mu_a
    sig_b = F.avg_pool2d(b * b, 7, 1, 3) - mu_b * mu_b
    sig_ab = F.avg_pool2d(a * b, 7, 1, 3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (sig_a + sig_b + c2))
    return float(ssim_map.mean().item())


def compute_sharpness(vid: torch.Tensor) -> float:
    """Mean Laplacian variance across frames (higher = sharper edges/textures)."""
    frames = (vid[0].permute(1, 2, 3, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    vals = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    return float(np.mean(vals))


def compute_temporal_l1(vid: torch.Tensor) -> float:
    return float((vid[:, :, 1:] - vid[:, :, :-1]).abs().mean().item())


@torch.no_grad()
def run_unipc(pipe, prompt_embeds, neg_embeds, z_init, num_steps: int, flow_shift: float, guidance_scale: float = 5.0):
    device = pipe.transformer.device
    tf_dtype = pipe.transformer.dtype
    cfg = dict(pipe.scheduler.config)
    cfg["flow_shift"] = flow_shift
    sched = UniPCMultistepScheduler.from_config(cfg)
    sched.set_timesteps(num_steps, device=device)

    z_t = z_init.to(device=device, dtype=torch.float32).clone()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in sched.timesteps:
        t_b = t.expand(1)
        z_in = z_t.to(tf_dtype)
        vc = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=prompt_embeds, return_dict=False)[0].float()
        vu = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=neg_embeds, return_dict=False)[0].float()
        v_cfg = vu + guidance_scale * (vc - vu)
        z_t = sched.step(v_cfg, t, z_t, return_dict=False)[0]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return z_t, dt


@torch.no_grad()
def run_euler(pipe, prompt_embeds, neg_embeds, z_init, sigmas: torch.Tensor, guidance_scale: float = 5.0):
    device = pipe.transformer.device
    tf_dtype = pipe.transformer.dtype
    sig_dev = sigmas.to(device=device, dtype=torch.float32)
    z_t = z_init.to(device=device, dtype=torch.float32).clone()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(len(sig_dev) - 1):
        s0, s1 = sig_dev[k], sig_dev[k + 1]
        t_b = torch.floor(s0 * 1000.0).clamp(0, 999).long().expand(1)
        z_in = z_t.to(tf_dtype)
        vc = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=prompt_embeds, return_dict=False)[0].float()
        vu = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=neg_embeds, return_dict=False)[0].float()
        v_cfg = vu + guidance_scale * (vc - vu)
        z_t = z_t + (s1 - s0) * v_cfg
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return z_t, dt


def save_side_by_side_gif(vid_list: list[tuple[str, torch.Tensor]], out_path: str, fps: int = 8):
    """Save a 2x2 or 1xN labeled side-by-side animated GIF for visual comparison."""
    import imageio.v2 as imageio

    n = len(vid_list)
    T = vid_list[0][1].shape[2]
    H, W = vid_list[0][1].shape[3], vid_list[0][1].shape[4]
    cols = 2 if n == 4 else n
    rows = (n + cols - 1) // cols

    frames_out = []
    for t in range(T):
        grid = np.zeros((rows * (H + 28), cols * W, 3), dtype=np.uint8)
        for idx, (label, vid) in enumerate(vid_list):
            r, c = divmod(idx, cols)
            img = (vid[0, :, t].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            y0, x0 = r * (H + 28), c * W
            grid[y0 : y0 + 28, x0 : x0 + W] = 20
            cv2.putText(grid, label, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            grid[y0 + 28 : y0 + 28 + H, x0 : x0 + W] = img
        frames_out.append(grid)
    imageio.mimsave(out_path, frames_out, fps=fps, loop=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/mnt/disk2/deflow/outputs/nedo_solver_wan_ckpt.pt")
    parser.add_argument("--out-dir", type=str, default="/mnt/disk2/deflow/outputs")
    parser.add_argument("--skip-480p", action="store_true")
    args = parser.parse_args()

    device = "cuda:0"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = NeDOVideoODESolver(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded NeDOVideoODESolver ({model.count_parameters():,} params) from {args.ckpt}", flush=True)

    pipe = WanPipeline.from_pretrained(
        "/mnt/disk2/deflow/models/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.transformer.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()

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

    # Exact 50-step teacher sigma schedule (shift=3.0) + exact subgrids
    sig50, _ = make_flow_sigmas(50, flow_shift=3.0)
    sig_10_s5 = sig50[TEACHER_SUBGRIDS["10_shift5"]]
    sig_8_s5 = sig50[TEACHER_SUBGRIDS["8_shift5"]]
    sig_10_s3 = sig50[TEACHER_SUBGRIDS["10_shift3"]]

    # ================= PART 1: 6 UNSEEN TEST PROMPTS @ 320x512 (17f) =================
    print("\n================ PART 1: 6 UNSEEN TEST PROMPTS (320x512, 17f) ================", flush=True)
    method_names = [
        "UniPC_50_s3_ref",
        "UniPC_10_s3",
        "UniPC_10_s5",
        "Euler_10_s5",
        "NeDO_10_s3",
        "NeDO_10_s5",
        "UniPC_8_s5",
        "NeDO_8_s5",
    ]
    agg = {m: {"sec": [], "rmse": [], "psnr": [], "ssim": [], "sharp": [], "temp": []} for m in method_names}

    for p_idx, prompt in enumerate(TEST_PROMPTS):
        seed = 5000 + p_idx
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(
                prompt=prompt, negative_prompt=None, do_classifier_free_guidance=False,
                num_videos_per_prompt=1, max_sequence_length=256, device=device,
            )
            pe = pe.to(torch.bfloat16)

        gen = torch.Generator(device=device).manual_seed(seed)
        z_init = torch.randn((1, 16, 5, 40, 64), generator=gen, device=device, dtype=torch.float32)

        # Teacher reference
        z_ref, t_ref = run_unipc(pipe, pe, neg_embeds, z_init, num_steps=50, flow_shift=3.0)
        v_ref = decode_wan_latent(pipe.vae, z_ref).cpu()

        runs = [
            ("UniPC_50_s3_ref", z_ref, t_ref, v_ref),
        ]

        for mname, fn in [
            ("UniPC_10_s3", lambda: run_unipc(pipe, pe, neg_embeds, z_init, 10, 3.0)),
            ("UniPC_10_s5", lambda: run_unipc(pipe, pe, neg_embeds, z_init, 10, 5.0)),
            ("Euler_10_s5", lambda: run_euler(pipe, pe, neg_embeds, z_init, sig_10_s5)),
            ("NeDO_10_s3",  lambda: (lambda o: (o["latent"], o["total_sec"]))(model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_10_s3, height=320, width=512, num_frames=17, guidance_scale=5.0, seed=seed, prompt_embeds=pe, neg_embeds=neg_embeds, z_init=z_init))),
            ("NeDO_10_s5",  lambda: (lambda o: (o["latent"], o["total_sec"]))(model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_10_s5, height=320, width=512, num_frames=17, guidance_scale=5.0, seed=seed, prompt_embeds=pe, neg_embeds=neg_embeds, z_init=z_init))),
            ("UniPC_8_s5",  lambda: run_unipc(pipe, pe, neg_embeds, z_init, 8, 5.0)),
            ("NeDO_8_s5",   lambda: (lambda o: (o["latent"], o["total_sec"]))(model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_8_s5, height=320, width=512, num_frames=17, guidance_scale=5.0, seed=seed, prompt_embeds=pe, neg_embeds=neg_embeds, z_init=z_init))),
        ]:
            z_m, dt_m = fn()
            v_m = decode_wan_latent(pipe.vae, z_m).cpu()
            runs.append((mname, z_m, dt_m, v_m))

        print(f"\n[Test Prompt {p_idx+1}/6] {prompt[:78]}...", flush=True)
        for mname, z_m, dt_m, v_m in runs:
            rmse = float(torch.sqrt(F.mse_loss(z_m.float(), z_ref.float())).item())
            mse_px = float(F.mse_loss(v_m, v_ref).item())
            psnr = 99.0 if mse_px < 1e-10 else float(-10.0 * np.log10(mse_px))
            ssim = compute_ssim_video(v_m, v_ref)
            sharp = compute_sharpness(v_m)
            temp = compute_temporal_l1(v_m)
            agg[mname]["sec"].append(dt_m)
            agg[mname]["rmse"].append(rmse)
            agg[mname]["psnr"].append(psnr)
            agg[mname]["ssim"].append(ssim)
            agg[mname]["sharp"].append(sharp)
            agg[mname]["temp"].append(temp)
            print(f"  {mname:16s} | {dt_m:5.2f}s | lat_RMSE={rmse:.4f} | PSNR={psnr:5.2f} dB | SSIM={ssim:.4f} | sharp={sharp:6.1f}", flush=True)

        # Save visual strips for first 2 unseen test prompts!
        if p_idx in (0, 1):
            rmap = {m: (v, dt, float(torch.sqrt(F.mse_loss(z.float(), z_ref.float())).item())) for m, z, dt, v in runs}
            strip_dict = {
                f"Official UniPC 50st (Ref, {rmap['UniPC_50_s3_ref'][1]:.1f}s)": video_tensor_to_uint8(rmap["UniPC_50_s3_ref"][0]),
                f"Official UniPC 10st s3 ({rmap['UniPC_10_s3'][1]:.1f}s, RMSE {rmap['UniPC_10_s3'][2]:.2f})": video_tensor_to_uint8(rmap["UniPC_10_s3"][0]),
                f"Official UniPC 10st s5 ({rmap['UniPC_10_s5'][1]:.1f}s, RMSE {rmap['UniPC_10_s5'][2]:.2f})": video_tensor_to_uint8(rmap["UniPC_10_s5"][0]),
                f"NeDO-Solver 10st s5 ({rmap['NeDO_10_s5'][1]:.1f}s, RMSE {rmap['NeDO_10_s5'][2]:.2f})": video_tensor_to_uint8(rmap["NeDO_10_s5"][0]),
                f"Official UniPC 8st s5 ({rmap['UniPC_8_s5'][1]:.1f}s, RMSE {rmap['UniPC_8_s5'][2]:.2f})": video_tensor_to_uint8(rmap["UniPC_8_s5"][0]),
                f"NeDO-Solver 8st s5 ({rmap['NeDO_8_s5'][1]:.1f}s, RMSE {rmap['NeDO_8_s5'][2]:.2f})": video_tensor_to_uint8(rmap["NeDO_8_s5"][0]),
            }
            save_video_comparison_strip(
                strip_dict,
                str(out_dir / f"nedo_solver_unseen_test{p_idx+1}_strip.png"),
                title=f"Unseen Test Prompt {p_idx+1} (320x512, 17f): 50-Step Teacher vs 10 & 8-Step Solvers",
            )
            save_side_by_side_gif(
                [
                    (f"50st Teacher ({rmap['UniPC_50_s3_ref'][1]:.1f}s)", rmap["UniPC_50_s3_ref"][0]),
                    (f"UniPC 10st default ({rmap['UniPC_10_s3'][1]:.1f}s)", rmap["UniPC_10_s3"][0]),
                    (f"UniPC 10st shift=5 ({rmap['UniPC_10_s5'][1]:.1f}s)", rmap["UniPC_10_s5"][0]),
                    (f"NeDO-Solver 10st ({rmap['NeDO_10_s5'][1]:.1f}s)", rmap["NeDO_10_s5"][0]),
                ],
                str(out_dir / f"nedo_solver_unseen_test{p_idx+1}_2x2.gif"),
                fps=8,
            )

    # Print summary table
    print("\n================ SUMMARY ACROSS 6 UNSEEN TEST PROMPTS (320x512, 17f) ================")
    ref_sec = float(np.mean(agg["UniPC_50_s3_ref"]["sec"]))
    summary_320 = {}
    for m in method_names:
        s = {k: float(np.mean(v)) for k, v in agg[m].items()}
        s["speedup"] = ref_sec / max(s["sec"], 1e-6)
        summary_320[m] = s
        print(
            f"{m:16s} | {s['sec']:5.2f}s ({s['speedup']:4.1f}x) | "
            f"lat_RMSE={s['rmse']:.4f} | PSNR={s['psnr']:5.2f} dB | "
            f"SSIM={s['ssim']:.4f} | sharp={s['sharp']:6.1f} | tempL1={s['temp']:.4f}"
        )

    # ================= PART 2: ZERO-SHOT NATIVE 480x832 (33f) =================
    summary_480 = {}
    if not args.skip_480p:
        print("\n================ PART 2: ZERO-SHOT NATIVE 480x832 (33 FRAMES) ================", flush=True)
        for idx_480, prompt in enumerate(TEST_PROMPTS[:2]):
            seed = 7000 + idx_480
            with torch.no_grad():
                pe, _ = pipe.encode_prompt(
                    prompt=prompt, negative_prompt=None, do_classifier_free_guidance=False,
                    num_videos_per_prompt=1, max_sequence_length=256, device=device,
                )
                pe = pe.to(torch.bfloat16)
            gen = torch.Generator(device=device).manual_seed(seed)
            z_init = torch.randn((1, 16, 9, 60, 104), generator=gen, device=device, dtype=torch.float32)

            z_ref, t_ref = run_unipc(pipe, pe, neg_embeds, z_init, 50, 3.0)
            v_ref = decode_wan_latent(pipe.vae, z_ref).cpu()

            runs480 = [("UniPC_50_s3_ref", z_ref, t_ref, v_ref)]
            for mname, fn in [
                ("UniPC_10_s3", lambda: run_unipc(pipe, pe, neg_embeds, z_init, 10, 3.0)),
                ("UniPC_10_s5", lambda: run_unipc(pipe, pe, neg_embeds, z_init, 10, 5.0)),
                ("NeDO_10_s5",  lambda: (lambda o: (o["latent"], o["total_sec"]))(model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_10_s5, height=480, width=832, num_frames=33, guidance_scale=5.0, seed=seed, prompt_embeds=pe, neg_embeds=neg_embeds, z_init=z_init))),
                ("NeDO_8_s5",   lambda: (lambda o: (o["latent"], o["total_sec"]))(model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_8_s5, height=480, width=832, num_frames=33, guidance_scale=5.0, seed=seed, prompt_embeds=pe, neg_embeds=neg_embeds, z_init=z_init))),
            ]:
                z_m, dt_m = fn()
                v_m = decode_wan_latent(pipe.vae, z_m).cpu()
                runs480.append((mname, z_m, dt_m, v_m))

            print(f"\n[Native 480p Test {idx_480+1}] {prompt[:78]}...", flush=True)
            res_p = {}
            for mname, z_m, dt_m, v_m in runs480:
                rmse = float(torch.sqrt(F.mse_loss(z_m.float(), z_ref.float())).item())
                mse_px = float(F.mse_loss(v_m, v_ref).item())
                psnr = 99.0 if mse_px < 1e-10 else float(-10.0 * np.log10(mse_px))
                ssim = compute_ssim_video(v_m, v_ref)
                sharp = compute_sharpness(v_m)
                spd = t_ref / max(dt_m, 1e-6)
                res_p[mname] = {"sec": dt_m, "speedup": spd, "rmse": rmse, "psnr": psnr, "ssim": ssim, "sharp": sharp}
                print(f"  {mname:16s} | {dt_m:5.2f}s ({spd:4.1f}x) | lat_RMSE={rmse:.4f} | PSNR={psnr:5.2f} dB | SSIM={ssim:.4f} | sharp={sharp:6.1f}", flush=True)
            summary_480[f"prompt_{idx_480+1}"] = res_p

            rmap = {m: (v, dt, res_p[m]["rmse"], res_p[m]["psnr"]) for m, _, dt, v in runs480}
            save_video_comparison_strip(
                {
                    f"Official UniPC 50st ({rmap['UniPC_50_s3_ref'][1]:.1f}s)": video_tensor_to_uint8(rmap["UniPC_50_s3_ref"][0]),
                    f"Official UniPC 10st s3 ({rmap['UniPC_10_s3'][1]:.1f}s, {rmap['UniPC_10_s3'][3]:.1f}dB)": video_tensor_to_uint8(rmap["UniPC_10_s3"][0]),
                    f"Official UniPC 10st s5 ({rmap['UniPC_10_s5'][1]:.1f}s, {rmap['UniPC_10_s5'][3]:.1f}dB)": video_tensor_to_uint8(rmap["UniPC_10_s5"][0]),
                    f"NeDO-Solver 10st ({rmap['NeDO_10_s5'][1]:.1f}s, {rmap['NeDO_10_s5'][3]:.1f}dB)": video_tensor_to_uint8(rmap["NeDO_10_s5"][0]),
                    f"NeDO-Solver 8st ({rmap['NeDO_8_s5'][1]:.1f}s, {rmap['NeDO_8_s5'][3]:.1f}dB)": video_tensor_to_uint8(rmap["NeDO_8_s5"][0]),
                },
                str(out_dir / f"nedo_solver_native480p_test{idx_480+1}_strip.png"),
                title=f"ZERO-SHOT Native 480x832 (33f) Test {idx_480+1}: 50-Step Official vs 10 & 8-Step Solvers",
            )
            save_side_by_side_gif(
                [
                    (f"50st Official ({rmap['UniPC_50_s3_ref'][1]:.1f}s)", rmap["UniPC_50_s3_ref"][0]),
                    (f"UniPC 10st default ({rmap['UniPC_10_s3'][1]:.1f}s)", rmap["UniPC_10_s3"][0]),
                    (f"UniPC 10st shift=5 ({rmap['UniPC_10_s5'][1]:.1f}s)", rmap["UniPC_10_s5"][0]),
                    (f"NeDO-Solver 10st ({rmap['NeDO_10_s5'][1]:.1f}s)", rmap["NeDO_10_s5"][0]),
                ],
                str(out_dir / f"nedo_solver_native480p_test{idx_480+1}_2x2.gif"),
                fps=12,
            )
            # Also save full-res individual GIF of NeDO-Solver 10st 480p vs Official 50st 480p
            import imageio.v2 as imageio
            imageio.mimsave(str(out_dir / f"nedo_solver_native480p_test{idx_480+1}_10st.gif"), video_tensor_to_uint8(rmap["NeDO_10_s5"][0]), fps=12, loop=0)
            imageio.mimsave(str(out_dir / f"wan_official_native480p_test{idx_480+1}_50st.gif"), video_tensor_to_uint8(rmap["UniPC_50_s3_ref"][0]), fps=12, loop=0)

    with open(out_dir / "nedo_solver_eval_results.json", "w") as f:
        json.dump({"summary_320": summary_320, "summary_480": summary_480}, f, indent=2)
    print(f"\nSaved full JSON results to {out_dir / 'nedo_solver_eval_results.json'}")


if __name__ == "__main__":
    main()
