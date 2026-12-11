#!/usr/bin/env python3
"""Step 4: 2-Swap Phase-Batched Multi-Bucket Teacher Trajectory Collector on RTX 4080.

Collects 26 new 40-step Official UniPC trajectories for Wan2.2-I2V-A14B FP8 across missing
aspect ratios, clip lengths, and synthetic domains (strictly disjoint from all test scenes!):
  - 16 Vertical 9:16 (352x640, 17f) — heavy human/portrait + motion + animal mix
  -  4 Square   1:1  (480x480, 17f)
  -  4 Longer   9:16 (352x640, 33f, T_lat=9!) — teaches multi-second temporal horizon
  -  2 Synthetic Non-DAVIS Graphic (640x352 & 352x640, 17f) — distinct from test synth_editorial

Uses ONLY 2 total 14B expert loads (Phase A High-Noise -> Phase B Low-Noise) with dynamic
tail-block CPU offload so it fits comfortably on RTX 4080 (15.57 GB) in ~55 minutes!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine, load_wan22_a14b_fp8_expert
from scripts.run_wan22_a14b_v2_pipeline import ALL_V2_TRAIN_CASES
from scripts.validate_wan22_vertical_and_ood_4080 import DAVIS_DIR, DynamicBlockOffloadManager, fit_image
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc, run_cfg

OUT_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_v21_multibucket_trajs")


def make_synth_train_image(variant: int, w: int = 800, h: int = 800) -> Image.Image:
    """Two distinct synthetic graphic training images (strictly different from test synth_editorial)."""
    if variant == 0:
        img = Image.new("RGB", (w, h), (22, 26, 40))
        d = ImageDraw.Draw(img)
        for y in range(h):
            t = y / h
            d.line([(0, y), (w, y)], fill=(int(18 + 30 * t), int(22 + 18 * t), int(48 + 40 * (1 - t))))
        # Neon vertical columns + glowing orbs
        colors = [(255, 80, 140), (60, 220, 255), (250, 200, 70), (140, 95, 255)]
        for i in range(6):
            x0 = int(w * (0.08 + i * 0.145))
            c = colors[i % len(colors)]
            d.rectangle([x0, int(h * 0.18), x0 + int(w * 0.08), int(h * 0.88)], fill=c, outline=(255, 255, 255), width=3)
        d.ellipse([int(w * 0.28), int(h * 0.10), int(w * 0.72), int(h * 0.54)], outline=(255, 240, 180), width=10)
        return img
    else:
        img = Image.new("RGB", (w, h), (245, 240, 228))
        d = ImageDraw.Draw(img)
        # Warm geometric mid-century poster style
        d.polygon([(0, h), (w * 0.45, h * 0.25), (w * 0.90, h)], fill=(205, 85, 55))
        d.polygon([(w * 0.25, h), (w * 0.70, h * 0.18), (w, h)], fill=(45, 110, 115))
        d.ellipse([int(w * 0.12), int(h * 0.12), int(w * 0.42), int(h * 0.42)], fill=(240, 185, 65), outline=(30, 30, 30), width=5)
        for k in range(10):
            y = int(h * (0.55 + k * 0.042))
            d.line([(0, y), (w, y)], fill=(35, 45, 55), width=3)
        return img


def build_specs() -> list[dict]:
    pr_map = {seq: pr for seq, pr in ALL_V2_TRAIN_CASES}
    # 16 Vertical 9:16 (352x640, 17f) — prioritizes human figures, faces, dancers, athletes + animals/vehicles
    vert17_seqs = [
        "lucia", "lady-running", "cat-girl", "dance-jump",
        "dance-twirl", "breakdance", "walking", "color-run",
        "tennis", "hockey", "longboard", "swing",
        "horsejump-high", "kite-surf", "bear", "flamingo",
    ]
    # 4 Square 1:1 (480x480, 17f)
    sq17_seqs = ["blackswan", "car-turn", "motocross-jump", "goat"]
    # 4 Longer-clip Vertical 9:16 (352x640, 33f -> T_lat=9!)
    vert33_seqs = ["lucia", "dance-twirl", "lady-running", "horsejump-high"]

    specs = []
    idx = 0
    for seq in vert17_seqs:
        specs.append(dict(
            fname=f"mb_{idx:02d}_vert17_{seq}.pt", bucket="vert_9x16_17f",
            img_src=f"davis:{seq}", width=352, height=640, frames=17, seed=100 + idx, offload=3,
            prompt=pr_map[seq],
        ))
        idx += 1
    for seq in sq17_seqs:
        specs.append(dict(
            fname=f"mb_{idx:02d}_sq17_{seq}.pt", bucket="square_1x1_17f",
            img_src=f"davis:{seq}", width=480, height=480, frames=17, seed=200 + idx, offload=5,
            prompt=pr_map[seq],
        ))
        idx += 1
    for seq in vert33_seqs:
        specs.append(dict(
            fname=f"mb_{idx:02d}_vert33_{seq}.pt", bucket="vert_9x16_33f",
            img_src=f"davis:{seq}", width=352, height=640, frames=33, seed=300 + idx, offload=6,
            prompt=pr_map[seq],
        ))
        idx += 1
    # 2 Synthetic non-DAVIS training scenes (distinct from test synth_editorial!)
    specs.append(dict(
        fname=f"mb_{idx:02d}_synth_land17.pt", bucket="synth_land_17f",
        img_src="synth:0", width=640, height=352, frames=17, seed=400, offload=3,
        prompt="A smooth slow cinematic glide across glowing neon geometric columns and floating graphic shapes, crisp sharp edges.",
    ))
    idx += 1
    specs.append(dict(
        fname=f"mb_{idx:02d}_synth_vert17.pt", bucket="synth_vert_17f",
        img_src="synth:1", width=352, height=640, frames=17, seed=401, offload=3,
        prompt="A gentle stylized camera pan across colorful mid-century geometric mountain illustrations and crisp graphic lines.",
    ))
    return specs


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[MultiBucket-Collect] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    specs = build_specs()
    pending = [s for s in specs if not (OUT_DIR / s["fname"]).exists()]
    print(f"[MultiBucket-Collect] Total specs: {len(specs)}, Pending: {len(pending)}", flush=True)
    if not pending:
        print("[MultiBucket-Collect] All 26 multi-bucket trajectories already collected!", flush=True)
        return

    t_all = time.perf_counter()
    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([s["prompt"] for s in pending] + [DEFAULT_NEG_PROMPT]))
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache = {}
    for s in pending:
        if s["img_src"].startswith("davis:"):
            seq = s["img_src"].split(":", 1)[1]
            raw = Image.open(DAVIS_DIR / seq / "00000.jpg")
        else:
            raw = make_synth_train_image(int(s["img_src"].split(":", 1)[1]), 800, 800)
        img_fit = fit_image(raw, s["width"], s["height"], "crop")
        cond_cache[s["fname"]] = eng.prepare_i2v_condition(img_fit, s["height"], s["width"], s["frames"]).cpu()
    eng.vae.to("cpu")
    del eng.vae
    eng.vae = None
    gc.collect()
    torch.cuda.empty_cache()

    # Initialize teacher states
    states = {}
    for s in pending:
        fn = s["fname"]
        T_lat = (s["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(s["seed"])
        z0 = torch.randn((1, 16, T_lat, s["height"] // 8, s["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        sched = make_unipc(40, device="cpu", flow_shift=5.0)
        states[fn] = {
            "z_t": z0,
            "k": 0,
            "sched": sched,
            "rec_z": [z0[0].to(torch.float16)],
            "rec_vc": [],
            "rec_vu": [],
            "rec_eid": [],
        }

    mgr = DynamicBlockOffloadManager("cuda:0")
    guidance_scale = 3.5
    boundary_ts = 900.0

    # ---- PHASE A: HIGH-NOISE 14B FP8 ONCE ----
    print("\n================ COLLECT PHASE A: HIGH-NOISE (SINGLE LOAD) ================", flush=True)
    t_a = time.perf_counter()
    high_expert = load_wan22_a14b_fp8_expert(eng.high_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for i, s in enumerate(pending):
        fn = s["fname"]
        st = states[fn]
        configure_expert_offload(high_expert, s["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[fn].to("cuda:0")
        pe_dev = prompt_embs[s["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        sched = st["sched"]
        sched.sigmas = sched.sigmas.to("cuda:0")
        sched.timesteps = sched.timesteps.to("cuda:0")
        z_t = st["z_t"].to("cuda:0")

        t_c = time.perf_counter()
        k = st["k"]
        while k < len(sched.timesteps):
            t_k = sched.timesteps[k]
            t_sc = float(t_k.item())
            if t_sc < boundary_ts:
                break
            vc, vu, _ = run_cfg(high_expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
            st["rec_vc"].append(vc[0].cpu().to(torch.float16))
            st["rec_vu"].append(vu[0].cpu().to(torch.float16))
            st["rec_eid"].append(0)
            v_cfg = vu + guidance_scale * (vc - vu)
            z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
            st["rec_z"].append(z_t[0].cpu().to(torch.float16))
            k += 1

        st["z_t"] = z_t.cpu()
        st["k"] = k
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.cpu()
        del cond_dev, pe_dev, ne_dev, z_t
        torch.cuda.empty_cache()
        print(f"  [Hi {i+1:2d}/{len(pending)}] {fn:30s} ({s['width']}x{s['height']} {s['frames']}f) {k} steps in {time.perf_counter()-t_c:.1f}s", flush=True)

    mgr.detach()
    del high_expert
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Collect Phase A DONE in {(time.perf_counter()-t_a)/60:.1f} min]", flush=True)

    # ---- PHASE B: LOW-NOISE 14B FP8 ONCE ----
    print("\n================ COLLECT PHASE B: LOW-NOISE (SINGLE LOAD) ================", flush=True)
    t_b = time.perf_counter()
    low_expert = load_wan22_a14b_fp8_expert(eng.low_path, device="cuda:0", compute_dtype=eng.compute_dtype)
    for i, s in enumerate(pending):
        fn = s["fname"]
        st = states[fn]
        configure_expert_offload(low_expert, s["offload"], mgr, "cuda:0")
        cond_dev = cond_cache[fn].to("cuda:0")
        pe_dev = prompt_embs[s["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
        ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to("cuda:0", dtype=eng.compute_dtype)
        sched = st["sched"]
        if hasattr(sched, "model_outputs"):
            sched.model_outputs = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
        if hasattr(sched, "timestep_list"):
            sched.timestep_list = [x.to("cuda:0") if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
        if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
            sched.last_sample = sched.last_sample.to("cuda:0")
        sched.sigmas = sched.sigmas.to("cuda:0")
        sched.timesteps = sched.timesteps.to("cuda:0")
        z_t = st["z_t"].to("cuda:0")

        t_c = time.perf_counter()
        k = st["k"]
        while k < len(sched.timesteps):
            t_k = sched.timesteps[k]
            t_sc = float(t_k.item())
            vc, vu, _ = run_cfg(low_expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)
            st["rec_vc"].append(vc[0].cpu().to(torch.float16))
            st["rec_vu"].append(vu[0].cpu().to(torch.float16))
            st["rec_eid"].append(1)
            v_cfg = vu + guidance_scale * (vc - vu)
            z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
            st["rec_z"].append(z_t[0].cpu().to(torch.float16))
            k += 1

        # Save trajectory in exact Wan2.2 format & immediately free memory!
        payload = {
            "split": "train",
            "bucket": s["bucket"],
            "seq": s["img_src"],
            "prompt": s["prompt"],
            "seed": s["seed"],
            "width": s["width"],
            "height": s["height"],
            "frames": s["frames"],
            "sigmas": sched.sigmas.float().cpu(),
            "timesteps": sched.timesteps.cpu(),
            "expert_ids": torch.tensor(st["rec_eid"], dtype=torch.int8),
            "z_traj": torch.stack(st["rec_z"], dim=0),
            "v_cond": torch.stack(st["rec_vc"], dim=0),
            "v_uncond": torch.stack(st["rec_vu"], dim=0),
            "condition_20ch": cond_cache[fn][0].to(torch.float16),
            "guidance_scale": guidance_scale,
            "flow_shift": 5.0,
            "boundary_ratio": 0.9,
        }
        torch.save(payload, OUT_DIR / fn)
        del states[fn], cond_dev, pe_dev, ne_dev, z_t, payload
        torch.cuda.empty_cache()
        print(f"  [Lo {i+1:2d}/{len(pending)}] Saved {fn:30s} in {time.perf_counter()-t_c:.1f}s", flush=True)

    mgr.detach()
    del low_expert
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n[MultiBucket-Collect] ALL {len(pending)} TRAJECTORIES SAVED in {(time.perf_counter()-t_all)/60:.1f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
