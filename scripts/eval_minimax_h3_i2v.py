"""MiniMax-H3 FL2VA (Image-to-Video + Audio) INT8 ConvRot Benchmark with NeDO-Solver.

Wires MiniMax-H3's full native FL2VA path:
  1. Qwen3-VL-32B Vision (bf16) + 50-layer INT8 ConvRot LM multimodal conditioning
  2. MiniMax-H3 FP16 Video VAE single-frame keyframe anchor encoding (t_cond = 0.999)
  3. 50-layer MiniMax-H3 INT8 ConvRot DiT (1 NFE/step!)
  4. Zero-shot evaluation of our existing NeDOOmniODESolver (trained purely on T2VA!) on real
     unseen DAVIS 2017 Image-to-Video scenes (dog, bmx-trees, surf) at 384x640 (22f) AND 512x896 (22f),
     measuring exact wall-clock timing (encode, DiT, VAE, total), Video RMSE, Audio RMSE, PSNR, SSIM, Sharpness!
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nedo_diff.minimax_h3_engine import (
    decode_minimax_h3_video,
    encode_fl2va_qwen3vl_int8,
    encode_minimax_h3_keyframe,
    load_minimax_h3_dit,
    load_minimax_h3_video_vae,
)
from nedo_diff.ode_solver import NeDOOmniODESolver, make_minimax_h3_sigmas
from nedo_diff.video_viz import save_video_comparison_strip
from scripts.collect_wan22_i2v_trajectories import TEST_CASES
from scripts.eval_nedo_solver import compute_sharpness, compute_ssim_video, compute_temporal_l1, save_side_by_side_gif
from scripts.run_wan22_a14b_fp8_pipeline import _save_zoom_detail_strip


DAVIS_ROOT = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
OUT_DIR = Path("/mnt/disk2/deflow/outputs")
H3_CKPT = OUT_DIR / "nedo_solver_minimax_h3_ckpt.pt"
H3_SHARP_CKPT = OUT_DIR / "nedo_solver_minimax_h3_sharp_ckpt.pt"
EVAL_JSON = OUT_DIR / "nedo_solver_minimax_h3_i2v_eval.json"

H3_SUBGRIDS = {
    "8_exact": [0, 4, 8, 12, 16, 20, 24, 27, 30],
    "6_exact": [0, 5, 10, 15, 20, 25, 30],
    "4_exact": [0, 8, 15, 23, 30],
}


@torch.no_grad()
def run_h3_fl2va_euler(
    dit,
    refined_text: torch.Tensor,
    text_token_tags: torch.Tensor,
    kf_latent: torch.Tensor,
    z_v0: torch.Tensor,
    z_a0: torch.Tensor,
    sig_v: torch.Tensor,
    sig_a: torch.Tensor,
) -> dict:
    zv = z_v0.clone()
    za = z_a0.clone()
    n_steps = len(sig_v) - 1
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(n_steps):
        sv0, sv1 = float(sig_v[k].item()), float(sig_v[k + 1].item())
        sa0, sa1 = float(sig_a[k].item()), float(sig_a[k + 1].item())
        vv, va = dit.forward_fl2va(zv, za, refined_text, text_token_tags, kf_latent, sv0, sa0)
        zv = zv + (sv0 - sv1) * vv
        za = za + (sa0 - sa1) * va
    torch.cuda.synchronize()
    return {"z_v": zv, "z_a": za, "dit_sec": time.perf_counter() - t0}


@torch.no_grad()
def run_h3_fl2va_nedo(
    dit,
    solver: NeDOOmniODESolver,
    refined_text: torch.Tensor,
    text_token_tags: torch.Tensor,
    kf_latent: torch.Tensor,
    z_v0: torch.Tensor,
    z_a0: torch.Tensor,
    sig_v: torch.Tensor,
    sig_a: torch.Tensor,
) -> dict:
    dev = z_v0.device
    zv = z_v0.clone()
    za = z_a0.clone()
    n_steps = len(sig_v) - 1

    vp1_v = vp2_v = veff_v = hp_v = sc_v = None
    vp1_a = vp2_a = veff_a = hp_a = sc_a = None

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    solver_ms = 0.0
    for k in range(n_steps):
        sv0, sv1 = float(sig_v[k].item()), float(sig_v[k + 1].item())
        sa0, sa1 = float(sig_a[k].item()), float(sig_a[k + 1].item())
        vv, va = dit.forward_fl2va(zv, za, refined_text, text_token_tags, kf_latent, sv0, sa0)

        ts0 = time.perf_counter()
        sv0_t = torch.tensor([sv0], device=dev, dtype=torch.float32)
        sv1_t = torch.tensor([sv1], device=dev, dtype=torch.float32)
        zv, veff_v_new, sc_v = solver.video_solver.step_velocity(
            z_t=zv, v_cond=vv, v_uncond=vv, sigma=sv0_t, sigma_next=sv1_t, guidance_scale=1.0,
            v_prev1=vp1_v, v_prev2=vp2_v, v_eff_prev=veff_v, h_prev=hp_v, scale_prev=sc_v,
        )
        vp2_v, vp1_v, veff_v = vp1_v, vv, veff_v_new
        hp_v = (sv0_t - sv1_t).clamp(min=1e-5)

        sa0_t = torch.tensor([sa0], device=dev, dtype=torch.float32)
        sa1_t = torch.tensor([sa1], device=dev, dtype=torch.float32)
        B_a, C_a, Ch_a, T_a = za.shape
        za_2d = za.permute(0, 2, 1, 3).reshape(B_a * Ch_a, C_a, T_a)
        va_2d = va.permute(0, 2, 1, 3).reshape(B_a * Ch_a, C_a, T_a)
        za_next_2d, veff_a_new, sc_a = solver.audio_solver.step_velocity(
            z_t=za_2d, v_pred=va_2d, sigma=sa0_t.expand(B_a * Ch_a), sigma_next=sa1_t.expand(B_a * Ch_a),
            sigma_vid=sv0_t.expand(B_a * Ch_a), h_vid=hp_v.expand(B_a * Ch_a),
            v_prev1=vp1_a, v_prev2=vp2_a, v_eff_prev=veff_a, h_prev=hp_a, scale_prev=sc_a,
        )
        za = za_next_2d.reshape(B_a, Ch_a, C_a, T_a).permute(0, 2, 1, 3).contiguous()
        vp2_a, vp1_a, veff_a = vp1_a, va_2d, veff_a_new
        hp_a = (sa0_t - sa1_t).clamp(min=1e-5).expand(B_a * Ch_a)
        solver_ms += (time.perf_counter() - ts0) * 1000.0

    torch.cuda.synchronize()
    return {"z_v": zv, "z_a": za, "dit_sec": time.perf_counter() - t0, "solver_ms": solver_ms}


def main():
    device = "cuda:0"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 3 flagship unseen DAVIS I2V scenes: dog, bmx-trees, surf (same scenes as Wan2.2-5B & Wan2.2-A14B!)
    scenes = [c for c in TEST_CASES if c[0] in ("dog", "bmx-trees", "surf")]

    # 1. Encode all 3 multimodal (Image + Prompt) inputs with Qwen3-VL-32B Vision + INT8 ConvRot LM
    t_enc0 = time.perf_counter()
    items = []
    pil_imgs = {}
    for seq, prompt in scenes:
        img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
        pil_imgs[seq] = img
        items.append((seq, prompt, img))
    vl_cache = encode_fl2va_qwen3vl_int8(items, device=device)
    vl_enc_sec = time.perf_counter() - t_enc0
    print(f"Qwen3-VL FL2VA multimodal encoding for {len(scenes)} scenes: {vl_enc_sec:.2f}s total ({vl_enc_sec/len(scenes):.2f}s/scene)", flush=True)

    # 2. Encode keyframes with MiniMax-H3 FP16 Video VAE at 384x640 AND 512x896, then offload VAE during DiT run
    vae, l_mean, l_std = load_minimax_h3_video_vae(device=device)
    kf_384 = {}
    kf_512 = {}
    t_kf0 = time.perf_counter()
    for seq, _ in scenes:
        kf_384[seq] = encode_minimax_h3_keyframe(vae, pil_imgs[seq], 384, 640, seed=42).cpu()
        kf_512[seq] = encode_minimax_h3_keyframe(vae, pil_imgs[seq], 512, 896, seed=42).cpu()
    kf_enc_sec = time.perf_counter() - t_kf0
    print(f"Encoded {len(scenes)} keyframes at 384x640 + 512x896 in {kf_enc_sec:.2f}s", flush=True)
    vae.to("cpu")
    torch.cuda.empty_cache()

    # 3. Load 50-layer MiniMax-H3 INT8 ConvRot DiT + existing & Perceptual-Sharpened NeDOOmniODESolvers
    dit = load_minimax_h3_dit(device=device)
    ck = torch.load(H3_CKPT, map_location="cpu", weights_only=False)
    solver = NeDOOmniODESolver(**ck["model_kwargs"]).to(device).eval()
    solver.load_state_dict(ck["model"])

    ck_s = torch.load(H3_SHARP_CKPT, map_location="cpu", weights_only=False)
    solver_sharp = NeDOOmniODESolver(**ck_s["model_kwargs"]).to(device).eval()
    solver_sharp.load_state_dict(ck_s["model"])
    print(f"Loaded zero-shot NeDOOmniODESolver + Perceptual-Sharpened NeDOOmniODESolver ({solver.count_parameters():,} params)", flush=True)

    sig_v30, _ = make_minimax_h3_sigmas(31, shift=12.0)
    sig_a30, _ = make_minimax_h3_sigmas(31, shift=3.0)

    methods = ["Euler_30_ref", "Euler_8", "NeDO_8", "NeDO_Sharp_8", "Euler_6", "NeDO_6", "NeDO_Sharp_6", "Euler_4", "NeDO_4", "NeDO_Sharp_4"]

    lat_store_384 = {seq: {} for seq, _ in scenes}
    timing_384 = {seq: {} for seq, _ in scenes}
    lat_store_512 = {}
    timing_512 = {}

    print("\n=== MINIMAX-H3 FL2VA (I2V) BENCHMARK @ 384x640 (17f, 5 lat frames, 1 NFE/step) ===", flush=True)
    for s_idx, (seq, prompt) in enumerate(scenes):
        refined = dit.refine_text(vl_cache[seq]["embeds"].to(device))
        tags = vl_cache[seq]["token_tags"]
        kf = kf_384[seq].to(device)

        gen_v = torch.Generator(device=device).manual_seed(9100 + s_idx)
        gen_a = torch.Generator(device=device).manual_seed(9200 + s_idx)
        z_v0 = torch.randn((1, 24, 5, 384 // 16, 640 // 16), generator=gen_v, device=device, dtype=torch.float32)
        z_a0 = torch.randn((1, 32, 2, 32), generator=gen_a, device=device, dtype=torch.float32)

        runs = {
            "Euler_30_ref": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30, sig_a30),
            "Euler_8": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["8_exact"]], sig_a30[H3_SUBGRIDS["8_exact"]]),
            "NeDO_8": run_h3_fl2va_nedo(dit, solver, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["8_exact"]], sig_a30[H3_SUBGRIDS["8_exact"]]),
            "NeDO_Sharp_8": run_h3_fl2va_nedo(dit, solver_sharp, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["8_exact"]], sig_a30[H3_SUBGRIDS["8_exact"]]),
            "Euler_6": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["6_exact"]], sig_a30[H3_SUBGRIDS["6_exact"]]),
            "NeDO_6": run_h3_fl2va_nedo(dit, solver, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["6_exact"]], sig_a30[H3_SUBGRIDS["6_exact"]]),
            "NeDO_Sharp_6": run_h3_fl2va_nedo(dit, solver_sharp, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["6_exact"]], sig_a30[H3_SUBGRIDS["6_exact"]]),
            "Euler_4": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["4_exact"]], sig_a30[H3_SUBGRIDS["4_exact"]]),
            "NeDO_4": run_h3_fl2va_nedo(dit, solver, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["4_exact"]], sig_a30[H3_SUBGRIDS["4_exact"]]),
            "NeDO_Sharp_4": run_h3_fl2va_nedo(dit, solver_sharp, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["4_exact"]], sig_a30[H3_SUBGRIDS["4_exact"]]),
        }
        zv_ref = runs["Euler_30_ref"]["z_v"]
        za_ref = runs["Euler_30_ref"]["z_a"]
        print(f"\nScene '{seq}' (384x640, 17f):", flush=True)
        for m in methods:
            r = runs[m]
            v_rmse = float(torch.sqrt(F.mse_loss(r["z_v"], zv_ref) + 1e-12).item()) if m != "Euler_30_ref" else 0.0
            a_rmse = float(torch.sqrt(F.mse_loss(r["z_a"], za_ref) + 1e-12).item()) if m != "Euler_30_ref" else 0.0
            lat_store_384[seq][m] = r["z_v"].cpu()
            timing_384[seq][m] = dict(dit_sec=r["dit_sec"], v_rmse=v_rmse, a_rmse=a_rmse, solver_ms=r.get("solver_ms", 0.0))
            print(f"  {m:13s} | dit={r['dit_sec']:5.2f}s | v_RMSE={v_rmse:.4f} | a_RMSE={a_rmse:.4f}", flush=True)

    # Also run higher-res 512x896 (22f, 7 lat frames, audio_t=37) on flagship 'dog' I2V scene!
    print("\n=== MINIMAX-H3 FL2VA (I2V) HIGH-RES BENCHMARK @ 512x896 (22f, 7 lat frames) — 'dog' ===", flush=True)
    seq_hi = "dog"
    refined = dit.refine_text(vl_cache[seq_hi]["embeds"].to(device))
    tags = vl_cache[seq_hi]["token_tags"]
    kf = kf_512[seq_hi].to(device)
    gen_v = torch.Generator(device=device).manual_seed(9500)
    gen_a = torch.Generator(device=device).manual_seed(9600)
    z_v0 = torch.randn((1, 24, 7, 512 // 16, 896 // 16), generator=gen_v, device=device, dtype=torch.float32)
    z_a0 = torch.randn((1, 32, 2, 37), generator=gen_a, device=device, dtype=torch.float32)
    runs_hi = {
        "Euler_30_ref": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30, sig_a30),
        "Euler_8": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["8_exact"]], sig_a30[H3_SUBGRIDS["8_exact"]]),
        "NeDO_8": run_h3_fl2va_nedo(dit, solver, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["8_exact"]], sig_a30[H3_SUBGRIDS["8_exact"]]),
        "NeDO_Sharp_8": run_h3_fl2va_nedo(dit, solver_sharp, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["8_exact"]], sig_a30[H3_SUBGRIDS["8_exact"]]),
        "Euler_6": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["6_exact"]], sig_a30[H3_SUBGRIDS["6_exact"]]),
        "NeDO_6": run_h3_fl2va_nedo(dit, solver, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["6_exact"]], sig_a30[H3_SUBGRIDS["6_exact"]]),
        "NeDO_Sharp_6": run_h3_fl2va_nedo(dit, solver_sharp, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["6_exact"]], sig_a30[H3_SUBGRIDS["6_exact"]]),
        "Euler_4": run_h3_fl2va_euler(dit, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["4_exact"]], sig_a30[H3_SUBGRIDS["4_exact"]]),
        "NeDO_4": run_h3_fl2va_nedo(dit, solver, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["4_exact"]], sig_a30[H3_SUBGRIDS["4_exact"]]),
        "NeDO_Sharp_4": run_h3_fl2va_nedo(dit, solver_sharp, refined, tags, kf, z_v0, z_a0, sig_v30[H3_SUBGRIDS["4_exact"]], sig_a30[H3_SUBGRIDS["4_exact"]]),
    }
    zv_ref_hi, za_ref_hi = runs_hi["Euler_30_ref"]["z_v"], runs_hi["Euler_30_ref"]["z_a"]
    for m in methods:
        r = runs_hi[m]
        v_rmse = float(torch.sqrt(F.mse_loss(r["z_v"], zv_ref_hi) + 1e-12).item()) if m != "Euler_30_ref" else 0.0
        a_rmse = float(torch.sqrt(F.mse_loss(r["z_a"], za_ref_hi) + 1e-12).item()) if m != "Euler_30_ref" else 0.0
        lat_store_512[m] = r["z_v"].cpu()
        timing_512[m] = dict(dit_sec=r["dit_sec"], v_rmse=v_rmse, a_rmse=a_rmse, solver_ms=r.get("solver_ms", 0.0))
        print(f"  512p {m:13s} | dit={r['dit_sec']:5.2f}s | v_RMSE={v_rmse:.4f} | a_RMSE={a_rmse:.4f}", flush=True)

    # 4. Unload 21 GB DiT -> move Video VAE back to GPU -> decode all videos & compute pixel metrics + save strips/GIFs!
    del dit
    gc.collect()
    torch.cuda.empty_cache()
    vae.to(device=device, dtype=torch.float16)

    agg_384 = {m: {"dit_sec": [], "vae_sec": [], "v_rmse": [], "a_rmse": [], "psnr": [], "ssim": [], "sharp": [], "temp": []} for m in methods}
    per_scene_384 = {}

    for seq, _ in scenes:
        per_scene_384[seq] = {}
        vids_f, vids_u8 = {}, {}
        t_v0 = time.perf_counter()
        ref_f = decode_minimax_h3_video(vae, lat_store_384[seq]["Euler_30_ref"], l_mean, l_std)  # [1, 3, T, H, W]
        ref_vae_s = time.perf_counter() - t_v0
        vids_f["Euler_30_ref"] = ref_f
        vids_u8["Euler_30_ref"] = (ref_f[0].permute(1, 2, 3, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

        for m in methods:
            if m == "Euler_30_ref":
                vf = ref_f
                vs = ref_vae_s
                psnr, ssim = 99.0, 1.0
            else:
                tv = time.perf_counter()
                vf = decode_minimax_h3_video(vae, lat_store_384[seq][m], l_mean, l_std)
                vs = time.perf_counter() - tv
                vids_f[m] = vf
                vids_u8[m] = (vf[0].permute(1, 2, 3, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                psnr = float(-10.0 * np.log10(max(float(F.mse_loss(vf, ref_f).item()), 1e-10)))
                ssim = float(compute_ssim_video(vf, ref_f))
            sharp = float(compute_sharpness(vf))
            temp = float(compute_temporal_l1(vf))
            st = timing_384[seq][m]
            per_scene_384[seq][m] = dict(**st, vae_sec=vs, psnr=psnr, ssim=ssim, sharp=sharp, temp=temp)
            agg_384[m]["dit_sec"].append(st["dit_sec"])
            agg_384[m]["vae_sec"].append(vs)
            agg_384[m]["v_rmse"].append(st["v_rmse"])
            agg_384[m]["a_rmse"].append(st["a_rmse"])
            agg_384[m]["psnr"].append(psnr)
            agg_384[m]["ssim"].append(ssim)
            agg_384[m]["sharp"].append(sharp)
            agg_384[m]["temp"].append(temp)

        save_video_comparison_strip(
            {
                f"MiniMax-H3 FL2VA Euler 30st Ref ({per_scene_384[seq]['Euler_30_ref']['dit_sec']:.2f}s, sharp={per_scene_384[seq]['Euler_30_ref']['sharp']:.0f})": vids_u8["Euler_30_ref"],
                f"Native Euler 6st ({per_scene_384[seq]['Euler_6']['dit_sec']:.2f}s, {per_scene_384[seq]['Euler_6']['psnr']:.2f} dB, sharp={per_scene_384[seq]['Euler_6']['sharp']:.0f})": vids_u8["Euler_6"],
                f"NeDO-Omni 6st — NO Sharp ({per_scene_384[seq]['NeDO_6']['dit_sec']:.2f}s, {per_scene_384[seq]['NeDO_6']['psnr']:.2f} dB, sharp={per_scene_384[seq]['NeDO_6']['sharp']:.0f})": vids_u8["NeDO_6"],
                f"NeDO-Omni 6st — WITH Perceptual Sharp ({per_scene_384[seq]['NeDO_Sharp_6']['dit_sec']:.2f}s, {per_scene_384[seq]['NeDO_Sharp_6']['psnr']:.2f} dB, sharp={per_scene_384[seq]['NeDO_Sharp_6']['sharp']:.0f})": vids_u8["NeDO_Sharp_6"],
                f"NeDO-Omni 8st — WITH Perceptual Sharp ({per_scene_384[seq]['NeDO_Sharp_8']['dit_sec']:.2f}s, {per_scene_384[seq]['NeDO_Sharp_8']['psnr']:.2f} dB, sharp={per_scene_384[seq]['NeDO_Sharp_8']['sharp']:.0f})": vids_u8["NeDO_Sharp_8"],
            },
            str(OUT_DIR / f"minimax_h3_i2v_{seq}_384p.png"),
            num_frames=5,
            title=f"MiniMax-H3 FL2VA (I2V + Audio) INT8 ConvRot — Unseen DAVIS '{seq}' (384x640, 17f, 1 NFE/step)",
        )
        _save_zoom_detail_strip(
            {
                f"Teacher Euler 30st\n(sharp={per_scene_384[seq]['Euler_30_ref']['sharp']:.0f})": vids_u8["Euler_30_ref"],
                f"Native Euler 6st\n(sharp={per_scene_384[seq]['Euler_6']['sharp']:.0f})": vids_u8["Euler_6"],
                f"NeDO-Omni 6st (NO Sharp)\n(sharp={per_scene_384[seq]['NeDO_6']['sharp']:.0f})": vids_u8["NeDO_6"],
                f"NeDO-Omni 6st (WITH Sharp)\n(sharp={per_scene_384[seq]['NeDO_Sharp_6']['sharp']:.0f})": vids_u8["NeDO_Sharp_6"],
            },
            OUT_DIR / f"minimax_h3_i2v_sharp_zoom_{seq}_384p.png",
            frame_idx=8,
            title=f"MiniMax-H3 FL2VA I2V Perceptual Sharpening Micro-Texture Zoom ('{seq}', 384x640)",
        )
        save_side_by_side_gif(
            [
                (f"Euler 30st Ref ({per_scene_384[seq]['Euler_30_ref']['dit_sec']:.2f}s)", vids_f["Euler_30_ref"]),
                (f"Euler 6st ({per_scene_384[seq]['Euler_6']['dit_sec']:.2f}s)", vids_f["Euler_6"]),
                (f"NeDO 6st NoSharp ({per_scene_384[seq]['NeDO_6']['dit_sec']:.2f}s)", vids_f["NeDO_6"]),
                (f"NeDO 6st +Sharp ({per_scene_384[seq]['NeDO_Sharp_6']['dit_sec']:.2f}s)", vids_f["NeDO_Sharp_6"]),
            ],
            OUT_DIR / f"minimax_h3_i2v_{seq}_384p.gif",
            fps=8,
        )

    # Decode 512x896 flagship 'dog' I2V scene
    vids_hi_f, vids_hi_u8 = {}, {}
    metrics_512 = {}
    tv0 = time.perf_counter()
    ref_hi_f = decode_minimax_h3_video(vae, lat_store_512["Euler_30_ref"], l_mean, l_std)
    ref_hi_vs = time.perf_counter() - tv0
    vids_hi_f["Euler_30_ref"] = ref_hi_f
    vids_hi_u8["Euler_30_ref"] = (ref_hi_f[0].permute(1, 2, 3, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    for m in methods:
        if m == "Euler_30_ref":
            vf, vs, psnr, ssim = ref_hi_f, ref_hi_vs, 99.0, 1.0
        else:
            tv = time.perf_counter()
            vf = decode_minimax_h3_video(vae, lat_store_512[m], l_mean, l_std)
            vs = time.perf_counter() - tv
            vids_hi_f[m] = vf
            vids_hi_u8[m] = (vf[0].permute(1, 2, 3, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            psnr = float(-10.0 * np.log10(max(float(F.mse_loss(vf, ref_hi_f).item()), 1e-10)))
            ssim = float(compute_ssim_video(vf, ref_hi_f))
        metrics_512[m] = dict(
            **timing_512[m],
            vae_sec=vs,
            psnr=psnr,
            ssim=ssim,
            sharp=float(compute_sharpness(vf)),
            temp=float(compute_temporal_l1(vf)),
        )

    save_video_comparison_strip(
        {
            f"MiniMax-H3 FL2VA 512x896 Euler 30st Ref ({metrics_512['Euler_30_ref']['dit_sec']:.2f}s, sharp={metrics_512['Euler_30_ref']['sharp']:.0f})": vids_hi_u8["Euler_30_ref"],
            f"Native Euler 6st ({metrics_512['Euler_6']['dit_sec']:.2f}s, {metrics_512['Euler_6']['psnr']:.2f} dB, sharp={metrics_512['Euler_6']['sharp']:.0f})": vids_hi_u8["Euler_6"],
            f"NeDO-Omni 6st — NO Sharp ({metrics_512['NeDO_6']['dit_sec']:.2f}s, {metrics_512['NeDO_6']['psnr']:.2f} dB, sharp={metrics_512['NeDO_6']['sharp']:.0f})": vids_hi_u8["NeDO_6"],
            f"NeDO-Omni 6st — WITH Perceptual Sharp ({metrics_512['NeDO_Sharp_6']['dit_sec']:.2f}s, {metrics_512['NeDO_Sharp_6']['psnr']:.2f} dB, sharp={metrics_512['NeDO_Sharp_6']['sharp']:.0f})": vids_hi_u8["NeDO_Sharp_6"],
            f"NeDO-Omni 8st — WITH Perceptual Sharp ({metrics_512['NeDO_Sharp_8']['dit_sec']:.2f}s, {metrics_512['NeDO_Sharp_8']['psnr']:.2f} dB, sharp={metrics_512['NeDO_Sharp_8']['sharp']:.0f})": vids_hi_u8["NeDO_Sharp_8"],
        },
        str(OUT_DIR / "minimax_h3_i2v_dog_512p.png"),
        num_frames=5,
        title="MiniMax-H3 FL2VA (I2V + Audio) High-Res 512x896 (22f) — Unseen DAVIS 'dog' (No Sharp vs +Perceptual Sharp)",
    )
    _save_zoom_detail_strip(
        {
            f"Teacher Euler 30st\n(sharp={metrics_512['Euler_30_ref']['sharp']:.0f})": vids_hi_u8["Euler_30_ref"],
            f"Native Euler 6st\n(sharp={metrics_512['Euler_6']['sharp']:.0f})": vids_hi_u8["Euler_6"],
            f"NeDO-Omni 6st (NO Sharp)\n(sharp={metrics_512['NeDO_6']['sharp']:.0f})": vids_hi_u8["NeDO_6"],
            f"NeDO-Omni 6st (WITH Sharp)\n(sharp={metrics_512['NeDO_Sharp_6']['sharp']:.0f})": vids_hi_u8["NeDO_Sharp_6"],
        },
        OUT_DIR / "minimax_h3_i2v_sharp_zoom_dog_512p.png",
        frame_idx=10,
        title="MiniMax-H3 FL2VA 512x896 Perceptual Sharpening Micro-Texture Zoom ('dog')",
    )
    save_side_by_side_gif(
        [
            (f"Euler 30st Ref ({metrics_512['Euler_30_ref']['dit_sec']:.2f}s)", vids_hi_f["Euler_30_ref"]),
            (f"Euler 6st ({metrics_512['Euler_6']['dit_sec']:.2f}s)", vids_hi_f["Euler_6"]),
            (f"NeDO 6st NoSharp ({metrics_512['NeDO_6']['dit_sec']:.2f}s)", vids_hi_f["NeDO_6"]),
            (f"NeDO 6st +Sharp ({metrics_512['NeDO_Sharp_6']['dit_sec']:.2f}s)", vids_hi_f["NeDO_Sharp_6"]),
        ],
        OUT_DIR / "minimax_h3_i2v_dog_512p.gif",
        fps=8,
    )

    ref_s = float(np.mean(agg_384["Euler_30_ref"]["dit_sec"]))
    summary_384 = {}
    print("\n================ MINIMAX-H3 FL2VA I2V SUMMARY (3 UNSEEN DAVIS SCENES @ 384x640, 17f) ================", flush=True)
    for m in methods:
        dm = float(np.mean(agg_384[m]["dit_sec"]))
        vm = float(np.mean(agg_384[m]["vae_sec"]))
        summary_384[m] = {
            "dit_sec": dm,
            "vae_sec": vm,
            "speedup": ref_s / max(dm, 1e-6),
            "v_rmse": float(np.mean(agg_384[m]["v_rmse"])),
            "a_rmse": float(np.mean(agg_384[m]["a_rmse"])),
            "psnr": float(np.mean(agg_384[m]["psnr"])),
            "ssim": float(np.mean(agg_384[m]["ssim"])),
            "sharp": float(np.mean(agg_384[m]["sharp"])),
            "temp": float(np.mean(agg_384[m]["temp"])),
        }
        sm = summary_384[m]
        print(
            f"  {m:13s} | dit={sm['dit_sec']:5.2f}s ({sm['speedup']:4.1f}x) | vae={sm['vae_sec']:.2f}s | "
            f"v_RMSE={sm['v_rmse']:.4f} | a_RMSE={sm['a_rmse']:.4f} | PSNR={sm['psnr']:5.2f} dB | SSIM={sm['ssim']:.3f}",
            flush=True,
        )

    payload = {
        "backbone": "MiniMax-H3 FL2VA Pruned INT8 ConvRot (33B Omni I2V+Audio, 1 NFE/step)",
        "solver": "Zero-Shot NeDOOmniODESolver (492,866 params, trained purely on T2VA)",
        "qwen3vl_encode_sec_per_scene": vl_enc_sec / len(scenes),
        "keyframe_vae_encode_sec_per_scene": kf_enc_sec / (2 * len(scenes)),
        "summary_384p_3unseen": summary_384,
        "per_scene_384p": per_scene_384,
        "dog_512p_22f": metrics_512,
    }
    EVAL_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved MiniMax-H3 FL2VA I2V report -> {EVAL_JSON}", flush=True)


if __name__ == "__main__":
    main()
