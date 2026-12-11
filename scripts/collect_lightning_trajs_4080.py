#!/usr/bin/env python3
"""Phase B Step 1: Collect 48 Multi-Bucket 12-Step Lightning UniPC Teacher Trajectories on RTX 4080.

Uses 2-Swap Phase-Batching + lossless BF16 runtime LightX2V Lightning LoRAs (CFG=1.0, 1 NFE/step):
  - 16 Landscape 16:9 (640x352, 17f)
  - 14 Vertical  9:16 (352x640, 17f)
  -  6 Square    1:1  (480x480, 17f)
  -  4 Vertical  9:16 (352x640, 33f, T_lat=9)
  -  2 Landscape 16:9 (640x352, 33f, T_lat=9)
  -  2 Synthetic non-DAVIS (16:9 & 9:16, 17f)
  -  4 Held-out Validation clips (hike, gold-fish, rollerblade, skate-park — 2 land + 2 vert)
Strictly disjoint from all test scenes (lab-coat, parkour, dog, disc-jockey, synth_editorial).
Total runtime: ~15 min on RTX 4080 (~12 NFEs/clip, 100% UMT5 prompt cache hits!).
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_LIGHTNING_LORA_DIR,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.collect_wan22_multibucket_4080 import make_synth_train_image
from scripts.run_wan22_a14b_v2_pipeline import ALL_V2_TRAIN_CASES
from scripts.validate_wan22_vertical_and_ood_4080 import DAVIS_DIR, DynamicBlockOffloadManager, fit_image
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, make_unipc

OUT_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_lightning_trajs")
NUM_TEACHER_STEPS = 12


@torch.no_grad()
def run_ltx_teacher_phase(phase: str, expert, st: dict, cond_dev: torch.Tensor, pe_dev: torch.Tensor):
    dev = cond_dev.device
    boundary_ts = 900.0
    z_t = st["z_t"].to(dev)
    sched = st["sched"]
    if hasattr(sched, "model_outputs"):
        sched.model_outputs = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
    if hasattr(sched, "timestep_list"):
        sched.timestep_list = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
    if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
        sched.last_sample = sched.last_sample.to(dev)
    sched.sigmas = sched.sigmas.to(dev)
    sched.timesteps = sched.timesteps.to(dev)

    k = st["k"]
    while k < len(sched.timesteps):
        t_k = sched.timesteps[k]
        t_sc = float(t_k.item())
        is_low = t_sc < boundary_ts
        if phase == "high" and is_low:
            break
        x_in = torch.cat([z_t, cond_dev], dim=1).to(dtype=torch.bfloat16)
        t_in = torch.tensor([t_sc], device=dev, dtype=torch.float32)
        vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe_dev, return_dict=False)[0].float()
        st["v_cond"].append(vc[0].cpu().to(torch.float16))
        st["expert_ids"].append(1 if is_low else 0)
        z_t = sched.step(vc, t_k, z_t, return_dict=False)[0].float()
        st["z_traj"].append(z_t[0].cpu().to(torch.float16))
        k += 1

    if hasattr(sched, "model_outputs"):
        sched.model_outputs = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.model_outputs]
    if hasattr(sched, "timestep_list"):
        sched.timestep_list = [x.cpu() if isinstance(x, torch.Tensor) else x for x in sched.timestep_list]
    if hasattr(sched, "last_sample") and isinstance(sched.last_sample, torch.Tensor):
        sched.last_sample = sched.last_sample.cpu()
    st["z_t"] = z_t.cpu()
    st["k"] = k


def build_specs() -> list[dict]:
    pr_map = {seq: pr for seq, pr in ALL_V2_TRAIN_CASES}
    land17_seqs = [
        "bear", "blackswan", "boat", "breakdance", "bus", "car-turn",
        "classic-car", "cows", "dance-twirl", "drift-straight", "elephant", "flamingo",
        "goat", "horsejump-high", "kite-surf", "lucia",
    ]
    vert17_seqs = [
        "lucia", "lady-running", "cat-girl", "dance-jump", "dance-twirl", "breakdance",
        "walking", "color-run", "tennis", "hockey", "longboard", "swing",
        "horsejump-high", "kite-surf",
    ]
    sq17_seqs = ["blackswan", "car-turn", "motocross-jump", "goat", "bmx-bumps", "rallye"]
    vert33_seqs = ["lucia", "dance-twirl", "lady-running", "horsejump-high"]
    land33_seqs = ["kite-surf", "motocross-jump"]
    val_specs_raw = [
        ("hike", "land_16x9_17f", 640, 352, "A hiker with a backpack walks steadily along a scenic mountain ridge trail in crisp daylight."),
        ("gold-fish", "land_16x9_17f", 640, 352, "Bright orange goldfish swim gracefully through clear aquarium water with crisp reflections."),
        ("rollerblade", "vert_9x16_17f", 352, 640, "A person rollerblading smoothly forward along a sunlit park path with crisp motion."),
        ("skate-park", "vert_9x16_17f", 352, 640, "A skateboarder rides across a concrete skate park bowl with dynamic camera motion."),
    ]

    specs = []
    idx = 0
    for seq in land17_seqs:
        specs.append(dict(fname=f"ltx_tr_{idx:02d}_land17_{seq}.pt", split="train", bucket="land_16x9_17f",
                          img_src=f"davis:{seq}", width=640, height=352, frames=17, seed=6000 + idx, offload=5, prompt=pr_map[seq]))
        idx += 1
    for seq in vert17_seqs:
        specs.append(dict(fname=f"ltx_tr_{idx:02d}_vert17_{seq}.pt", split="train", bucket="vert_9x16_17f",
                          img_src=f"davis:{seq}", width=352, height=640, frames=17, seed=6100 + idx, offload=5, prompt=pr_map[seq]))
        idx += 1
    for seq in sq17_seqs:
        specs.append(dict(fname=f"ltx_tr_{idx:02d}_sq17_{seq}.pt", split="train", bucket="square_1x1_17f",
                          img_src=f"davis:{seq}", width=480, height=480, frames=17, seed=6200 + idx, offload=6, prompt=pr_map[seq]))
        idx += 1
    for seq in vert33_seqs:
        specs.append(dict(fname=f"ltx_tr_{idx:02d}_vert33_{seq}.pt", split="train", bucket="vert_9x16_33f",
                          img_src=f"davis:{seq}", width=352, height=640, frames=33, seed=6300 + idx, offload=8, prompt=pr_map[seq]))
        idx += 1
    for seq in land33_seqs:
        specs.append(dict(fname=f"ltx_tr_{idx:02d}_land33_{seq}.pt", split="train", bucket="land_16x9_33f",
                          img_src=f"davis:{seq}", width=640, height=352, frames=33, seed=6400 + idx, offload=8, prompt=pr_map[seq]))
        idx += 1
    specs.append(dict(fname=f"ltx_tr_{idx:02d}_synth_land17.pt", split="train", bucket="synth_land_17f",
                      img_src="synth:0", width=640, height=352, frames=17, seed=6500, offload=5,
                      prompt="A smooth slow cinematic glide across glowing neon geometric columns and floating graphic shapes, crisp sharp edges."))
    idx += 1
    specs.append(dict(fname=f"ltx_tr_{idx:02d}_synth_vert17.pt", split="train", bucket="synth_vert_17f",
                      img_src="synth:1", width=352, height=640, frames=17, seed=6501, offload=5,
                      prompt="A smooth slow cinematic tilt across warm mid-century geometric mountains and crisp bold poster shapes."))
    for vi, (seq, bkt, W, H, pr) in enumerate(val_specs_raw):
        specs.append(dict(fname=f"ltx_val_{vi:02d}_{seq}.pt", split="val", bucket=bkt,
                          img_src=f"davis:{seq}", width=W, height=H, frames=17, seed=6900 + vi, offload=5, prompt=pr))
    return specs


def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Collect-LTX-Trajs] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    specs = build_specs()
    pending = [s for s in specs if not (OUT_DIR / s["fname"]).exists()]
    print(f"[Collect-LTX-Trajs] Total specs={len(specs)}, pending={len(pending)}", flush=True)
    if not pending:
        print("[Collect-LTX-Trajs] All trajectories already collected!", flush=True)
        return

    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    prompts = list(dict.fromkeys([s["prompt"] for s in pending]))
    prompt_embs = eng.encode_prompts(prompts)
    eng.unload_text_encoder()

    eng.load_vae("cuda:0")
    cond_cache = {}
    for s in pending:
        if s["img_src"].startswith("davis:"):
            raw = Image.open(DAVIS_DIR / s["img_src"].split(":", 1)[1] / "00000.jpg").convert("RGB")
        else:
            raw = make_synth_train_image(int(s["img_src"].split(":", 1)[1]), 800, 800)
        cond_cache[s["fname"]] = eng.prepare_i2v_condition(fit_image(raw, s["width"], s["height"], "crop"), s["height"], s["width"], s["frames"]).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    states = {}
    for s in pending:
        T_lat = (s["frames"] - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(s["seed"])
        z0 = torch.randn((1, 16, T_lat, s["height"] // 8, s["width"] // 8), generator=gen, device="cuda:0", dtype=torch.float32).cpu()
        sched = make_unipc(NUM_TEACHER_STEPS, "cpu", 5.0)
        states[s["fname"]] = {
            "z_t": z0.clone(), "k": 0, "sched": sched,
            "sigmas": sched.sigmas.float().clone(), "timesteps": sched.timesteps.clone(),
            "z_traj": [z0[0].to(torch.float16)], "v_cond": [], "expert_ids": [],
        }

    mgr = DynamicBlockOffloadManager("cuda:0")
    lora_files = {
        "high": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"),
        "low": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"),
    }
    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        print(f"\n================ COLLECT PHASE {phase.upper()} ================", flush=True)
        expert = load_wan22_a14b_fp8_expert(path, device="cuda:0", compute_dtype=eng.compute_dtype)
        attach_lora_to_fp8_expert(expert, lora_files[phase], strength=1.0)
        torch.cuda.empty_cache()
        for idx, s in enumerate(pending):
            fn = s["fname"]
            configure_expert_offload(expert, s["offload"], mgr, "cuda:0")
            cond_dev = cond_cache[fn].to("cuda:0")
            pe_dev = prompt_embs[s["prompt"]].to("cuda:0", dtype=eng.compute_dtype)
            t_s = time.perf_counter()
            run_ltx_teacher_phase(phase, expert, states[fn], cond_dev, pe_dev)
            if (idx + 1) % 8 == 0 or (idx + 1) == len(pending):
                print(f"  [{phase} {idx+1}/{len(pending)}] {fn} ({time.perf_counter()-t_s:.1f}s) | elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)
            del cond_dev, pe_dev
            torch.cuda.empty_cache()
        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    for s in pending:
        fn = s["fname"]
        st = states[fn]
        assert len(st["v_cond"]) == NUM_TEACHER_STEPS, f"Expected {NUM_TEACHER_STEPS}, got {len(st['v_cond'])}"
        out = {
            "split": s["split"], "bucket": s["bucket"], "seq": s["img_src"],
            "prompt": s["prompt"], "seed": s["seed"],
            "width": s["width"], "height": s["height"], "frames": s["frames"],
            "sigmas": st["sigmas"], "timesteps": st["timesteps"],
            "expert_ids": torch.tensor(st["expert_ids"], dtype=torch.int8),
            "z_traj": torch.stack(st["z_traj"], dim=0),
            "v_cond": torch.stack(st["v_cond"], dim=0),
            "condition_20ch": cond_cache[fn][0].to(torch.float16),
            "guidance_scale": 1.0, "flow_shift": 5.0, "boundary_ratio": 0.9,
            "is_lightning_lora": True,
        }
        torch.save(out, OUT_DIR / fn)

    print(f"\n[DONE] Collected {len(pending)} 12-step Lightning UniPC trajectories in {(time.perf_counter()-t0)/60:.2f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
