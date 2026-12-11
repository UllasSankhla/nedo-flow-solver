"""Focused Head-to-Head Verification: 8-Step & 10-Step Wan2.2-I2V-A14B FP8 (Native 480x832, 33f)
with VGG-16 + Local Patch Gram Texture Sharpening vs. Standard NeDO vs. Official UniPC.

Directly tests why 6-step NeDO smoothed late frames (only 3 Low-Noise detail steps + MSE smoothing)
by comparing 8-step (3 Hi + 5 Lo) and 10-step (3 Hi + 7 Lo detail-weighted!) schedules with our new
VGG-16 + Patch Gram Texture sharpened checkpoint on the exact unseen DAVIS 480p scenes (dog, bmx-trees, surf).
Also saves a 2.4x micro-texture zoom strip on MiniMax-H3 512x896 comparing Standard vs. VGG-16 Sharpened!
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

from nedo_diff.ode_solver import NeDOVideoODESolver, make_flow_sigmas
from nedo_diff.video_viz import save_video_comparison_strip
from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine
from scripts.collect_wan22_i2v_trajectories import TEST_CASES
from scripts.eval_nedo_solver import compute_sharpness, compute_ssim_video, compute_temporal_l1, save_side_by_side_gif
from scripts.run_wan22_a14b_fp8_pipeline import (
    A14B_SUBGRIDS,
    CKPT_GATE,
    CKPT_SHARP,
    DAVIS_ROOT,
    OUT_DIR,
    _run_two_phase_jobs,
    _save_zoom_detail_strip,
)


def main():
    device = "cuda:0"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flagship = [c for c in TEST_CASES if c[0] in ("dog", "bmx-trees", "surf")]

    ck_gate = torch.load(CKPT_GATE, map_location="cpu", weights_only=False)
    solver_gate = NeDOVideoODESolver(**ck_gate["model_kwargs"]).to(device).eval()
    solver_gate.load_state_dict(ck_gate["model"])

    ck_sharp = torch.load(CKPT_SHARP, map_location="cpu", weights_only=False)
    solver_sharp = NeDOVideoODESolver(**ck_sharp["model_kwargs"]).to(device).eval()
    solver_sharp.load_state_dict(ck_sharp["model"])
    solvers = {"gate": solver_gate, "sharp": solver_sharp}

    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    all_prompts = [DEFAULT_NEG_PROMPT] + [p for _, p in flagship]
    prompt_cache = engine.encode_prompts(all_prompts)
    ne_cpu = prompt_cache[DEFAULT_NEG_PROMPT]
    engine.unload_text_encoder()

    engine.load_vae(device)
    H, W, F_cnt = 480, 832, 33
    cond_map = {}
    for seq, _ in flagship:
        img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
        cond_map[seq] = engine.prepare_i2v_condition(img, H, W, F_cnt).cpu()
    engine.vae.to("cpu")
    torch.cuda.empty_cache()

    sig40, ts40 = make_flow_sigmas(40, flow_shift=5.0)
    sig10, ts10 = make_flow_sigmas(10, flow_shift=5.0)
    sig8, ts8 = make_flow_sigmas(8, flow_shift=5.0)
    g8 = A14B_SUBGRIDS["8_exact"]  # 3 Hi + 5 Lo
    # Detail-preserving 10-step subgrid: 3 High-Noise steps (0, 5, 10) + 7 Low-Noise detail steps (15..36)!
    g10_detail = [0, 5, 10, 15, 19, 23, 27, 31, 35, 38, 40]
    gs = 3.5

    methods = [
        "UniPC_8",
        "NeDO_Gate_8",
        "NeDO_VGGSharp_8",
        "UniPC_10",
        "NeDO_Gate_10",
        "NeDO_VGGSharp_10",
    ]
    spec_map = {
        "UniPC_8": ("unipc", None, sig8, ts8),
        "NeDO_Gate_8": ("nedo", "gate", sig40[g8], ts40[g8[:-1]]),
        "NeDO_VGGSharp_8": ("nedo", "sharp", sig40[g8], ts40[g8[:-1]]),
        "UniPC_10": ("unipc", None, sig10, ts10),
        "NeDO_Gate_10": ("nedo", "gate", sig40[g10_detail], ts40[g10_detail[:-1]]),
        "NeDO_VGGSharp_10": ("nedo", "sharp", sig40[g10_detail], ts40[g10_detail[:-1]]),
    }

    jobs = []
    for s_idx, (seq, prompt) in enumerate(flagship):
        # Exact same seeds (8000 + s_idx) as Part B!
        gen = torch.Generator(device="cpu").manual_seed(8000 + s_idx)
        z_init = torch.randn((1, 16, (F_cnt - 1) // 4 + 1, H // 8, W // 8), generator=gen, dtype=torch.float32)
        for m in methods:
            kind, sk, sig, ts = spec_map[m]
            jobs.append(dict(
                seq=seq, method=m, key=f"{seq}:{m}", prompt=prompt,
                z_init=z_init, cond_20ch=cond_map[seq], kind=kind, solver_key=sk,
                sigmas=sig, timesteps=ts, guidance_scale=gs,
            ))

    _run_two_phase_jobs(jobs, engine.high_path, engine.low_path, prompt_cache, ne_cpu, solvers, device=device)

    by_key = {j["key"]: j for j in jobs}
    engine.vae.to(device=device, dtype=torch.float32)

    results = {}
    agg = {m: {"dit_sec": [], "sharp": [], "sharp_late": [], "temp": []} for m in methods}

    for seq, _ in flagship:
        results[seq] = {}
        vids_u8, vids_f = {}, {}
        for m in methods:
            j = by_key[f"{seq}:{m}"]
            vu8 = engine.decode_video(j["latent"].float())
            vf = torch.from_numpy(vu8).float().permute(3, 0, 1, 2) / 255.0
            vids_u8[m] = vu8
            vids_f[m] = vf
            sh_all = float(compute_sharpness(vf.unsqueeze(0)))
            sh_late = float(compute_sharpness(vf[:, 16:].unsqueeze(0)))  # specifically Frames 16..32!
            tmp = float(compute_temporal_l1(vf.unsqueeze(0)))
            results[seq][m] = dict(dit_sec=j["dit_sec"], sharp=sh_all, sharp_late=sh_late, temp=tmp)
            agg[m]["dit_sec"].append(j["dit_sec"])
            agg[m]["sharp"].append(sh_all)
            agg[m]["sharp_late"].append(sh_late)
            agg[m]["temp"].append(tmp)
            print(
                f"  {seq:10s} | {m:16s} | dit={j['dit_sec']:5.1f}s | sharp_all={sh_all:5.1f} | "
                f"sharp_late(F16-32)={sh_late:5.1f} | temp={tmp:.4f}",
                flush=True,
            )

        save_video_comparison_strip(
            {
                f"Official UniPC 8st ({results[seq]['UniPC_8']['dit_sec']:.1f}s, late_sharp={results[seq]['UniPC_8']['sharp_late']:.0f})": vids_u8["UniPC_8"],
                f"NeDO+Gate 8st — NO Sharp ({results[seq]['NeDO_Gate_8']['dit_sec']:.1f}s, late_sharp={results[seq]['NeDO_Gate_8']['sharp_late']:.0f})": vids_u8["NeDO_Gate_8"],
                f"NeDO+Gate 8st — VGG16+PatchGram Sharp ({results[seq]['NeDO_VGGSharp_8']['dit_sec']:.1f}s, late_sharp={results[seq]['NeDO_VGGSharp_8']['sharp_late']:.0f})": vids_u8["NeDO_VGGSharp_8"],
                f"Official UniPC 10st ({results[seq]['UniPC_10']['dit_sec']:.1f}s, late_sharp={results[seq]['UniPC_10']['sharp_late']:.0f})": vids_u8["UniPC_10"],
                f"NeDO+Gate 10st (3Hi+7Lo) — NO Sharp ({results[seq]['NeDO_Gate_10']['dit_sec']:.1f}s, late_sharp={results[seq]['NeDO_Gate_10']['sharp_late']:.0f})": vids_u8["NeDO_Gate_10"],
                f"NeDO+Gate 10st (3Hi+7Lo) — VGG16+PatchGram Sharp ({results[seq]['NeDO_VGGSharp_10']['dit_sec']:.1f}s, late_sharp={results[seq]['NeDO_VGGSharp_10']['sharp_late']:.0f})": vids_u8["NeDO_VGGSharp_10"],
            },
            str(OUT_DIR / f"wan22_a14b_fp8_vgg16_8_10st_{seq}_480p.png"),
            num_frames=5,
            title=f"Wan2.2-I2V-A14B FP8: 8 & 10 Steps + VGG-16 Patch-Gram Sharpening ('{seq}', 480x832 33f)",
        )
        # Zoom on LATE Frame 24 (where 6-step smoothing showed up!)
        _save_zoom_detail_strip(
            {
                f"UniPC 10st\n(late_sharp={results[seq]['UniPC_10']['sharp_late']:.0f})": vids_u8["UniPC_10"],
                f"NeDO 8st (No Sharp)\n(late_sharp={results[seq]['NeDO_Gate_8']['sharp_late']:.0f})": vids_u8["NeDO_Gate_8"],
                f"NeDO 8st + VGG16-Gram\n(late_sharp={results[seq]['NeDO_VGGSharp_8']['sharp_late']:.0f})": vids_u8["NeDO_VGGSharp_8"],
                f"NeDO 10st + VGG16-Gram\n(late_sharp={results[seq]['NeDO_VGGSharp_10']['sharp_late']:.0f})": vids_u8["NeDO_VGGSharp_10"],
            },
            OUT_DIR / f"wan22_a14b_fp8_vgg16_sharp_zoom_{seq}_480p.png",
            frame_idx=24,
            title=f"Late-Frame (F24) Micro-Texture Zoom: 8 & 10 Steps + VGG-16 Patch-Gram ('{seq}', 480x832)",
        )

    print("\n=== AGGREGATE 8 & 10 STEP VGG-16 SHARPENING SUMMARY (3 UNSEEN 480p SCENES) ===", flush=True)
    summary = {}
    for m in methods:
        summary[m] = {k: float(np.mean(v)) for k, v in agg[m].items()}
        s = summary[m]
        print(f"  {m:18s} | dit={s['dit_sec']:5.1f}s | sharp_all={s['sharp']:5.1f} | sharp_late(F16-32)={s['sharp_late']:5.1f} | temp={s['temp']:.4f}", flush=True)

    (OUT_DIR / "wan22_a14b_fp8_vgg16_8_10st_eval.json").write_text(json.dumps({"summary": summary, "per_scene": results}, indent=2))
    print("Saved -> /mnt/disk2/deflow/outputs/wan22_a14b_fp8_vgg16_8_10st_eval.json", flush=True)


if __name__ == "__main__":
    main()
