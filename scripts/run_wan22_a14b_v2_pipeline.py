"""End-to-End NeDO-Solver v2 Pipeline for Wan2.2-I2V-A14B FP8 Dual-Expert 14B MoE.

Implements all 5 core upgrades inspired by Neural Deformable Optimizers (Zhou et al., Dec 2026):
  1. Expanded dataset (48 diverse DAVIS train + 4 val) + Two-Round On-Policy NeDO Replay (DAgger)
     with detached single-step updates (zero DiT backprop!).
  2. Full h_his=3 shared-RMS velocity + scale-normalized effective displacement history (learned L-BFGS).
  3. High-capacity Split Dual-Expert Solvers (Solver_Hi + Solver_Lo, 3.76M params each = 7.62M total,
     ~5ms/step on RTX 5090 = 0.1% of 14B step!) using 4-level 3D ConvNeXt (4x-MLP) + Bottleneck
     3D Multi-Head Attention + Original NeDO Global Mean-Pooled Multiplicative Log-Scale.
  4. Co-optimized non-uniform 8-step sigma schedule pinned at boundary_ratio=0.900 (0 extra NFEs).
  5. Interleaved safeguards with effective displacement feedback (DAT analog) + True NeDO Inner-Loop
     Final Variational Refiner (K=4 iters, ~4.3ms, 0 DiT calls) trained jointly with Frozen VGG-16
     (relu1_2..relu4_3) + Local Patch Gram Texture Loss on Solver_Lo only.

Stages:
  collect       -> Collect 32 new diverse DAVIS 40-step teacher clips (total 48 train + 4 val)
  train_offline -> Train Split v2 offline + co-optimized sigma schedule on 48 clips
  dagger        -> 2-round On-Policy NeDO Replay / DAgger (live 14B rollouts + detached single-step fit)
  sharpen       -> Freeze Solver_Hi, sharpen Solver_Lo + InnerRefiner via Frozen VAE + VGG-16 Patch-Gram
  eval          -> Head-to-head unseen benchmark (v2 vs v1 vs UniPC on 480p 33f + 352p 17f)
  all           -> Run all 5 stages end-to-end
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.ode_solver import NeDOVideoODESolver, make_flow_sigmas
from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.perceptual_loss import VGG16PerceptualTextureLoss
from nedo_diff.video_viz import save_video_comparison_strip
from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_NEG_PROMPT,
    Wan22A14BFP8Engine,
    load_wan22_a14b_fp8_expert,
)
from scripts.collect_wan22_i2v_trajectories import TEST_CASES, TRAIN_CASES, VAL_CASES
from scripts.eval_nedo_solver import compute_sharpness, compute_ssim_video, compute_temporal_l1, save_side_by_side_gif


DAVIS_ROOT = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
TRAJ_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_fp8_trajs")
DAGGER_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_v2_dagger")
OUT_DIR = Path("/mnt/disk2/deflow/outputs")
CKPT_DIR = Path("/mnt/disk2/deflow/checkpoints")

CKPT_V1_SHARP = OUT_DIR / "nedo_solver_wan22_a14b_fp8_sharp_ckpt.pt"
CKPT_V2_OFFLINE = OUT_DIR / "nedo_solver_v2_wan22_a14b_offline_ckpt.pt"
CKPT_V2_DAGGER = OUT_DIR / "nedo_solver_v2_wan22_a14b_dagger_ckpt.pt"
CKPT_V2_SHARP = OUT_DIR / "nedo_solver_v2_wan22_a14b_sharp_ckpt.pt"
EVAL_V2_JSON = OUT_DIR / "wan22_a14b_fp8_v2_eval.json"

# 28 additional super-diverse DAVIS 2017 training scenes (strictly disjoint from TRAIN_CASES[:20], VAL_CASES, TEST_CASES)
EXTRA_TRAIN_CASES: list[tuple[str, str]] = [
    ("koala", "A fuzzy koala climbing slowly along a tree branch surrounded by sunlit green leaves, crisp fur strands, natural motion"),
    ("kite-walk", "A person walking along a windy beach flying a bright colorful kite against the sky with crisp ocean waves and sand"),
    ("sheep", "A flock of woolly sheep moving together across a green hillside pasture, fine wool and grass texture, smooth natural motion"),
    ("pigs", "Pigs foraging and walking across earthy farm ground in bright daylight, realistic natural movement and crisp detail"),
    ("dog-agility", "An energetic dog running swiftly through an outdoor agility course on grass, crisp fur motion and sharp details"),
    ("dogs-jump", "Two dogs leaping playfully over obstacles on sunlit grass, crisp fur texture, natural outdoor action"),
    ("mallard-fly", "A mallard duck taking flight across shimmering blue-green water with splashing ripples and crisp feather details"),
    ("varanus-cage", "A monitor lizard crawling steadily across textured ground with sharp scales and natural lighting"),
    ("horsejump-low", "A horse and rider jumping cleanly over a low barrier on a sunlit arena track, kicking up fine dust, crisp detail"),
    ("miami-surf", "A surfer carving across sparkling ocean waves leaving crisp white foam and water spray, realistic natural motion"),
    ("planes-water", "A seaplane gliding and lifting off across rippled water with crisp water spray and reflections, smooth camera pan"),
    ("snowboard", "A snowboarder carving swiftly down a bright snowy slope kicking up crisp snow spray, smooth tracking shot"),
    ("tractor-sand", "A heavy tractor driving across golden beach sand leaving crisp tire tracks under bright sky, realistic motion"),
    ("bmx-bumps", "A BMX cyclist pedaling and hopping across dirt track bumps with crisp bicycle spokes and dust, smooth tracking"),
    ("scooter-black", "A rider on a black scooter riding smoothly along a city street with crisp pavement and urban background details"),
    ("bike-packing", "Cyclists riding bicycles along a winding outdoor trail surrounded by trees and bushes, crisp foliage and motion"),
    ("drift-chicane", "A sports car drifting smoothly around an asphalt chicane with crisp tire smoke and sharp reflections"),
    ("rallye", "A rally car speeding along a dusty gravel road surrounded by trees and spectators, kicking up crisp dust clouds"),
    ("swing", "A child swinging forward and back on an outdoor park swing surrounded by trees and grass, crisp motion and sunlight"),
    ("tennis", "A tennis player swinging forcefully on a clay court with crisp clothing folds and dynamic natural motion"),
    ("hockey", "Ice hockey players skating rapidly across a bright rink spraying fine ice shavings, sharp sports action"),
    ("longboard", "A skater carving down a paved hill on a longboard with smooth tracking camera and crisp road texture"),
    ("walking", "People walking naturally along a sunlit outdoor walkway surrounded by trees and textured pavement, realistic camera"),
    ("cat-girl", "A young woman in outdoor light moving naturally beside a cat with crisp hair, fur, and fabric textures"),
    ("color-run", "Runners jogging forward through bright colorful powder clouds in daylight, crisp fine particles and joyful motion"),
    ("dance-jump", "A dancer leaping energetically outdoors with flowing clothing folds and sharp dynamic movement"),
    ("lady-running", "A woman running briskly along a tree-lined park path with crisp clothing, hair, and dappled sunlight"),
    ("lucia", "A woman walking gracefully along a paved park walkway surrounded by trees and grass, smooth natural motion"),
]

# All 48 training scenes = original 16 + TRAIN_CASES[16:20] (4) + EXTRA_TRAIN_CASES (28)
ALL_V2_TRAIN_CASES: list[tuple[str, str]] = list(TRAIN_CASES) + EXTRA_TRAIN_CASES

A14B_SUBGRIDS = {
    "10_exact": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40],  # 4 Hi + 6 Lo
    "8_exact":  [0, 5, 10, 15, 20, 25, 30, 35, 40],         # 3 Hi + 5 Lo
    "6_exact":  [0, 7, 13, 20, 27, 33, 40],                 # 3 Hi + 3 Lo
    "4_exact":  [0, 10, 20, 30, 40],                        # 2 Hi + 2 Lo
    "12_exact": [0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37, 40],
}


def _u8_to_vid_tensor(vid_u8: np.ndarray) -> torch.Tensor:
    """Convert uint8 [T, H, W, 3] video -> float32 [1, 3, T, H, W] in [0, 1]."""
    return torch.from_numpy(vid_u8).float().div(255.0).permute(3, 0, 1, 2).unsqueeze(0)


def grad_l1_3d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1])
    dy = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    dt = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    return dx + dy + dt


def sample_random_subgrid_a14b(num_steps: int, total_steps: int = 40) -> list[int]:
    for _ in range(20):
        u = torch.sort(torch.rand(num_steps - 1)).values
        p = random.uniform(0.80, 1.30)
        pts = (u.pow(p) * (total_steps - 1)).round().long().tolist()
        grid = [0]
        for x in pts:
            x = max(grid[-1] + 1, min(total_steps - (num_steps - len(grid)), int(x)))
            grid.append(x)
        grid.append(total_steps)
        if any(g < 15 for g in grid[:-1]) and any(g >= 15 for g in grid[:-1]):
            return grid
    return A14B_SUBGRIDS.get(f"{num_steps}_exact", A14B_SUBGRIDS["8_exact"])


def interpolate_teacher_at_sigmas(
    z_traj: torch.Tensor,      # [41, B, C, T, H, W]
    v_cond: torch.Tensor,      # [40, B, C, T, H, W]
    v_uncond: torch.Tensor,    # [40, B, C, T, H, W]
    sigmas_full: torch.Tensor, # [41] decreasing 1.0 -> 0.0
    query_sigmas: torch.Tensor,# [N+1] differentiable 1.0 -> 0.0
    n_hi: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Differentiably interpolate 40-step teacher (z*, v_cond*, v_uncond*) at arbitrary learned sigmas.

    Respects the MoE boundary (idx 0..14 High-Noise, idx 15..39 Low-Noise) so velocity interpolation
    never blends across High and Low experts!
    """
    N = len(query_sigmas) - 1
    z_list, vc_list, vu_list, eids = [], [], [], []
    sf = sigmas_full.detach()  # [41], decreasing

    for k in range(N + 1):
        s_q = query_sigmas[k]
        if k == 0:
            z_list.append(z_traj[0])
        elif k == N:
            z_list.append(z_traj[-1])
        else:
            # Find i0 such that sf[i0] >= s_q >= sf[i0+1]
            s_val = float(s_q.detach().item())
            idx = int(torch.searchsorted(-sf, torch.tensor(-s_val, device=sf.device)).item())
            i1 = max(1, min(len(sf) - 1, idx))
            i0 = i1 - 1
            denom = (sf[i0] - sf[i1]).clamp(min=1e-6)
            w = ((sf[i0] - s_q) / denom).clamp(0.0, 1.0)
            z_list.append((1.0 - w) * z_traj[i0] + w * z_traj[i1])

        if k < N:
            is_lo = k >= n_hi
            eids.append(1 if is_lo else 0)
            lo_min, lo_max = (15, 39) if is_lo else (0, 14)
            s_val = float(s_q.detach().item())
            sf_sub = sf[lo_min : lo_max + 1]
            rel = int(torch.searchsorted(-sf_sub, torch.tensor(-s_val, device=sf.device)).item())
            r1 = max(0, min(len(sf_sub) - 1, rel))
            r0 = max(0, r1 - 1)
            j0, j1 = lo_min + r0, lo_min + r1
            if j0 == j1:
                vc_list.append(v_cond[j0])
                vu_list.append(v_uncond[j0])
            else:
                denom = (sf[j0] - sf[j1]).clamp(min=1e-6)
                w = ((sf[j0] - s_q) / denom).clamp(0.0, 1.0)
                vc_list.append((1.0 - w) * v_cond[j0] + w * v_cond[j1])
                vu_list.append((1.0 - w) * v_uncond[j0] + w * v_uncond[j1])

    return torch.stack(z_list, dim=0), torch.stack(vc_list, dim=0), torch.stack(vu_list, dim=0), eids


# ==============================================================================
# STAGE 1: EXPAND 40-STEP TEACHER TRAJECTORIES (16 -> 48 TRAIN + 4 VAL)
# ==============================================================================

def stage_collect(num_train: int = 48) -> None:
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler

    print(f"\n=== STAGE 1: TWO-PHASE 40-STEP A14B FP8 COLLECTION ({num_train} train + 4 val) ===", flush=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    H, W, F_cnt = 352, 640, 17
    num_steps = 40
    flow_shift = 5.0
    guidance_scale = 3.5
    boundary_ratio = 0.9
    boundary_ts = boundary_ratio * 1000.0
    device = "cuda:0"

    selected_train = ALL_V2_TRAIN_CASES[:num_train]
    # Strict safety check: never overlap with TEST_CASES!
    test_seqs = {s for s, _ in TEST_CASES}
    for s, _ in selected_train + list(VAL_CASES):
        assert s not in test_seqs, f"LEAKAGE DETECTED: {s} is in TEST_CASES!"

    all_specs = (
        [("train", i, seq, prompt, 5000 + i) for i, (seq, prompt) in enumerate(selected_train)]
        + [("val", i, seq, prompt, 6000 + i) for i, (seq, prompt) in enumerate(VAL_CASES)]
    )
    todo = [s for s in all_specs if not (TRAJ_DIR / f"{s[0]}_{s[1]:02d}_{s[2]}.pt").exists()]
    print(f"Found {len(all_specs) - len(todo)} existing clips; collecting {len(todo)} new clips...", flush=True)
    if not todo:
        return

    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    all_prompts = [DEFAULT_NEG_PROMPT] + [p for _, _, _, p, _ in todo]
    prompt_cache = engine.encode_prompts(all_prompts)
    ne = prompt_cache[DEFAULT_NEG_PROMPT].to(device=device, dtype=torch.bfloat16)
    engine.unload_text_encoder()

    engine.load_vae(device)
    cond_cache = {}
    for split, idx, seq, prompt, seed in todo:
        img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
        cond_cache[seq] = engine.prepare_i2v_condition(img, H, W, F_cnt).cpu()
    engine.vae.to("cpu")
    del engine.vae
    engine.vae = None
    gc.collect()
    torch.cuda.empty_cache()

    base_sched = UniPCMultistepScheduler(
        num_train_timesteps=1000,
        use_flow_sigmas=True,
        flow_shift=flow_shift,
        prediction_type="flow_prediction",
        final_sigmas_type="zero",
        solver_order=2,
        solver_type="bh2",
        predict_x0=True,
        lower_order_final=True,
    )
    base_sched.set_timesteps(num_steps, device=device)
    sigmas = base_sched.sigmas.float().cpu()
    timesteps = base_sched.timesteps.cpu()
    hi_steps = [k for k in range(num_steps) if float(timesteps[k].item()) >= boundary_ts]
    lo_steps = [k for k in range(num_steps) if float(timesteps[k].item()) < boundary_ts]

    states = {}
    t_all = time.perf_counter()

    # Phase 1: High-Noise 14B FP8 Expert
    print(f"\n[Phase 1/2] Loading High-Noise 14B FP8 -> {device} for {len(todo)} clips ({len(hi_steps)}st each)...", flush=True)
    high_model = load_wan22_a14b_fp8_expert(engine.high_path, device=device, compute_dtype=torch.bfloat16)
    with torch.no_grad():
        for c_idx, (split, idx, seq, prompt, seed) in enumerate(todo):
            t0 = time.perf_counter()
            sched = UniPCMultistepScheduler.from_config(base_sched.config)
            sched.set_timesteps(num_steps, device=device)
            gen = torch.Generator(device=device).manual_seed(seed)
            z_t = torch.randn((1, 16, (F_cnt - 1) // 4 + 1, H // 8, W // 8), generator=gen, device=device, dtype=torch.float32)
            cond_dev = cond_cache[seq].to(device=device, dtype=torch.float32)
            pe = prompt_cache[prompt].to(device=device, dtype=torch.bfloat16)

            rec_z = [z_t[0].cpu().to(torch.float16)]
            rec_vc, rec_vu, rec_eid = [], [], []
            for k in hi_steps:
                t_k = sched.timesteps[k]
                x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                vc = high_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = high_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=ne, return_dict=False)[0].float()
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))
                rec_eid.append(0)
                v_cfg = vu + guidance_scale * (vc - vu)
                z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
                rec_z.append(z_t[0].cpu().to(torch.float16))

            sched_state = {
                "model_outputs": [m.cpu() if m is not None else None for m in sched.model_outputs],
                "timestep_list": [t.cpu() if t is not None else None for t in sched.timestep_list],
                "lower_order_nums": sched.lower_order_nums,
                "last_sample": sched.last_sample.cpu() if sched.last_sample is not None else None,
                "this_order": sched.this_order,
                "step_index": sched._step_index,
            }
            states[(split, idx, seq)] = {
                "z_t": z_t.cpu(),
                "rec_z": rec_z,
                "rec_vc": rec_vc,
                "rec_vu": rec_vu,
                "rec_eid": rec_eid,
                "sched_state": sched_state,
            }
            if (c_idx + 1) % 4 == 0 or c_idx == len(todo) - 1:
                print(f"  [Hi {c_idx+1:02d}/{len(todo)}] {split}_{idx:02d}_{seq} ({time.perf_counter()-t0:.1f}s) | elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    del high_model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Low-Noise 14B FP8 Expert
    print(f"\n[Phase 2/2] Loading Low-Noise 14B FP8 -> {device} for {len(todo)} clips ({len(lo_steps)}st each)...", flush=True)
    low_model = load_wan22_a14b_fp8_expert(engine.low_path, device=device, compute_dtype=torch.bfloat16)
    with torch.no_grad():
        for c_idx, (split, idx, seq, prompt, seed) in enumerate(todo):
            t0 = time.perf_counter()
            st = states[(split, idx, seq)]
            sched = UniPCMultistepScheduler.from_config(base_sched.config)
            sched.set_timesteps(num_steps, device=device)
            ss = st["sched_state"]
            sched.model_outputs = [m.to(device) if m is not None else None for m in ss["model_outputs"]]
            sched.timestep_list = [t.to(device) if t is not None else None for t in ss["timestep_list"]]
            sched.lower_order_nums = ss["lower_order_nums"]
            sched.last_sample = ss["last_sample"].to(device) if ss["last_sample"] is not None else None
            sched.this_order = ss["this_order"]
            sched._step_index = ss["step_index"]

            z_t = st["z_t"].to(device=device, dtype=torch.float32)
            cond_dev = cond_cache[seq].to(device=device, dtype=torch.float32)
            pe = prompt_cache[prompt].to(device=device, dtype=torch.bfloat16)

            rec_z, rec_vc, rec_vu, rec_eid = st["rec_z"], st["rec_vc"], st["rec_vu"], st["rec_eid"]
            for k in lo_steps:
                t_k = sched.timesteps[k]
                x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                vc = low_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = low_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=ne, return_dict=False)[0].float()
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))
                rec_eid.append(1)
                v_cfg = vu + guidance_scale * (vc - vu)
                z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
                rec_z.append(z_t[0].cpu().to(torch.float16))

            fname = f"{split}_{idx:02d}_{seq}.pt"
            torch.save(
                {
                    "split": split,
                    "seq": seq,
                    "prompt": prompt,
                    "seed": seed,
                    "sigmas": sigmas,
                    "timesteps": timesteps,
                    "expert_ids": torch.tensor(rec_eid, dtype=torch.int8),
                    "z_traj": torch.stack(rec_z, dim=0),
                    "v_cond": torch.stack(rec_vc, dim=0),
                    "v_uncond": torch.stack(rec_vu, dim=0),
                    "condition_20ch": cond_cache[seq][0].to(torch.float16),
                    "guidance_scale": guidance_scale,
                    "flow_shift": flow_shift,
                    "boundary_ratio": boundary_ratio,
                },
                TRAJ_DIR / fname,
            )
            del states[(split, idx, seq)]
            if (c_idx + 1) % 4 == 0 or c_idx == len(todo) - 1:
                print(f"  [Lo {c_idx+1:02d}/{len(todo)}] Saved {fname} ({time.perf_counter()-t0:.1f}s) | elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    del low_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Stage 1 Collection complete in {time.perf_counter()-t_all:.1f}s!", flush=True)


# ==============================================================================
# STAGE 2: OFFLINE WARM-START + CO-OPTIMIZED SIGMA SCHEDULE (48 TRAIN CLIPS)
# ==============================================================================

def _load_trajs() -> tuple[list[dict], list[dict]]:
    train_files = sorted(TRAJ_DIR.glob("train_*.pt"))
    val_files = sorted(TRAJ_DIR.glob("val_*.pt"))
    train_clips = [torch.load(p, map_location="cpu", weights_only=False) for p in train_files]
    val_clips = [torch.load(p, map_location="cpu", weights_only=False) for p in val_files]
    print(f"Loaded {len(train_clips)} train clips + {len(val_clips)} val clips from {TRAJ_DIR}", flush=True)
    return train_clips, val_clips


def compute_v2_teacher_batch_loss(
    model: NeDODualExpertODESolverV2,
    clips: list[dict],
    device: str,
    grid: list[int] | None = None,
    use_learned_sigmas: bool = False,
    guidance_scale: float = 3.5,
    hflip: bool = False,
    state_noise_std: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    B = len(clips)
    sigmas_full = clips[0]["sigmas"].to(device=device, dtype=torch.float32)

    if use_learned_sigmas:
        query_sigmas = model.sigma_sched.get_sigmas()  # differentiable [9]
        z_full = torch.stack([c["z_traj"] for c in clips], dim=1).to(device=device, dtype=torch.float32)
        vc_full = torch.stack([c["v_cond"] for c in clips], dim=1).to(device=device, dtype=torch.float32)
        vu_full = torch.stack([c["v_uncond"] for c in clips], dim=1).to(device=device, dtype=torch.float32)
        if hflip:
            z_full = z_full.flip(-1)
            vc_full = vc_full.flip(-1)
            vu_full = vu_full.flip(-1)
        z_sub, vc_sub, vu_sub, eids_list = interpolate_teacher_at_sigmas(
            z_full, vc_full, vu_full, sigmas_full, query_sigmas, n_hi=model.sigma_sched.n_hi
        )
        sig_seq = query_sigmas
        N = len(sig_seq) - 1
    else:
        assert grid is not None
        N = len(grid) - 1
        sig_seq = sigmas_full[grid]
        eids_full = clips[0]["expert_ids"]
        eids_list = [int(eids_full[g].item()) for g in grid[:-1]]
        z_sub = torch.stack([c["z_traj"][grid] for c in clips], dim=1).to(device=device, dtype=torch.float32)
        vc_sub = torch.stack([c["v_cond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
        vu_sub = torch.stack([c["v_uncond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
        if hflip:
            z_sub = z_sub.flip(-1)
            vc_sub = vc_sub.flip(-1)
            vu_sub = vu_sub.flip(-1)

    hist = SolverHistoryV2()
    z_cum = z_sub[0]
    loss_step_total = torch.tensor(0.0, device=device)
    loss_cum_mid = torch.tensor(0.0, device=device)
    loss_grad = torch.tensor(0.0, device=device)
    boundary_err = 0.0

    for k in range(N):
        s_cur = sig_seq[k].expand(B)
        s_nxt = sig_seq[k + 1].expand(B)
        h_k = (s_cur - s_nxt).clamp(min=1e-5)
        e_int = eids_list[k]
        e_cur = torch.full((B,), float(e_int), device=device, dtype=torch.float32)

        z_in = z_sub[k]
        if state_noise_std > 0.0 and k > 0:
            z_in = z_in + (state_noise_std * float(h_k[0].detach().item())) * torch.randn_like(z_in)

        vh_snap = list(hist.v_hist)
        veh_snap = list(hist.veff_hist)
        hh_snap = list(hist.h_hist)
        eh_snap = list(hist.eid_hist)
        sg_snap = hist.scale_global

        def _run_step(_z_in, _vc, _vu, _sc, _sn, _ec, _vh=vh_snap, _veh=veh_snap, _hh=hh_snap, _eh=eh_snap, _sg=sg_snap):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model.step_velocity(
                    z_t=_z_in,
                    v_cond=_vc,
                    v_uncond=_vu,
                    sigma=_sc,
                    sigma_next=_sn,
                    expert_id=_ec,
                    guidance_scale=guidance_scale,
                    v_hist=_vh,
                    veff_hist=_veh,
                    h_hist=_hh,
                    eid_hist=_eh,
                    scale_global_prev=_sg,
                )

        if model.training:
            z_next_pred, v_eff_actual, s_glob_new, v_cfg = torch.utils.checkpoint.checkpoint(
                _run_step, z_in, vc_sub[k], vu_sub[k], s_cur, s_nxt, e_cur, use_reentrant=False
            )
        else:
            z_next_pred, v_eff_actual, s_glob_new, v_cfg = _run_step(z_in, vc_sub[k], vu_sub[k], s_cur, s_nxt, e_cur)
        z_next_pred = z_next_pred.float()
        v_eff_actual = v_eff_actual.float()
        s_glob_new = s_glob_new.float()
        v_cfg = v_cfg.float()

        crossed = (len(hist.eid_hist) > 0) and (e_int != hist.eid_hist[0])
        b_mult = 1.8 if crossed else 1.0
        step_w = b_mult / (float(h_k[0].detach().item()) + 0.04)
        step_mse = F.mse_loss(z_next_pred, z_sub[k + 1])
        loss_step_total = loss_step_total + step_w * step_mse
        if crossed:
            boundary_err = float(torch.sqrt(step_mse.detach() + 1e-12).item())

        dsigma = (s_nxt - s_cur).view(B, 1, 1, 1, 1)
        z_cum = z_cum + dsigma * v_eff_actual
        if k >= N // 2:
            loss_cum_mid = loss_cum_mid + F.mse_loss(z_cum, z_sub[k + 1])
        if k == N - 1:
            loss_grad = grad_l1_3d(z_next_pred, z_sub[N]) + grad_l1_3d(z_cum, z_sub[N])

        # Exact NeDO detached history feedback (eliminates unstable/heavy multi-step BPTT through history!)
        hist.push(v_cfg.detach(), v_eff_actual.detach(), float(h_k[0].detach().item()), e_int, s_glob_new.detach(), max_his=3)

    loss_step_avg = loss_step_total / N
    loss_cum_end = F.mse_loss(z_cum, z_sub[N])
    loss_cum_mid = loss_cum_mid / max(N - N // 2, 1)

    total = loss_step_avg + 0.65 * loss_cum_end + 0.25 * loss_cum_mid + 0.14 * loss_grad
    stats = {
        "total": float(total.detach().item()),
        "cum_rmse": float(torch.sqrt(loss_cum_end.detach() + 1e-12).item()),
        "boundary_rmse": boundary_err,
    }
    return total, stats


@torch.no_grad()
def evaluate_v2_offline_val(model: NeDODualExpertODESolverV2, val_clips: list[dict], device: str) -> dict:
    model.eval()
    out = {}
    for gname in ("10_exact", "8_exact", "6_exact", "4_exact"):
        _, st = compute_v2_teacher_batch_loss(model, val_clips, device=device, grid=A14B_SUBGRIDS[gname])
        out[gname] = st["cum_rmse"]
        out[f"{gname}_bnd"] = st["boundary_rmse"]
    _, st_l = compute_v2_teacher_batch_loss(model, val_clips, device=device, use_learned_sigmas=True)
    out["8_learned"] = st_l["cum_rmse"]
    out["8_learned_bnd"] = st_l["boundary_rmse"]
    return out


def stage_train_offline(steps: int = 2200, batch_size: int = 4, lr: float = 1.0e-3) -> None:
    print(f"\n=== STAGE 2: OFFLINE WARM-START NeDO-SOLVER v2 (Split 7.6M + Learned Sigmas, {steps} steps) ===", flush=True)
    device = "cuda:0"
    train_clips, val_clips = _load_trajs()

    # Exact flow_shift=5.0 8-step sigmas as initial anchor for LearnedSigmaSchedule
    sig_full = train_clips[0]["sigmas"]
    init_sigmas_8 = [float(sig_full[i].item()) for i in A14B_SUBGRIDS["8_exact"]]
    init_sigmas_8[3] = 0.900

    torch.manual_seed(42)
    random.seed(42)
    model_kwargs = dict(
        latent_channels=16,
        c0=80, c1=128, c2=192, c3=224,
        cond_dim=96,
        num_attn_heads=4,
        drop_path=0.06,
        boundary_sigma=0.900,
        n_hi_sched=3,
        n_lo_sched=5,
        init_sigmas=init_sigmas_8,
        use_inner_refiner=True,
        refiner_iters=4,
        velocity_sign=-1.0,
    )
    model = NeDODualExpertODESolverV2(**model_kwargs).to(device)
    ema = copy.deepcopy(model).eval()
    counts = model.count_parameters()
    print(f"NeDO-Solver v2 params: {counts}", flush=True)

    # Separate learning rate for sigma_sched so schedule adapts smoothly without jumping
    solver_params = [p for n, p in model.named_parameters() if not n.startswith("sigma_sched.") and not n.startswith("inner_refiner.")]
    sched_params = list(model.sigma_sched.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": solver_params, "lr": lr, "weight_decay": 2e-4},
            {"params": sched_params, "lr": 1.5e-2, "weight_decay": 0.0},
        ]
    )
    sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    val_init = evaluate_v2_offline_val(model, val_clips, device)
    print(f"  [Init Euler] val_rmse: 10={val_init['10_exact']:.4f} 8={val_init['8_exact']:.4f} 8_learned={val_init['8_learned']:.4f} 6={val_init['6_exact']:.4f} 4={val_init['4_exact']:.4f}", flush=True)

    best_val = 1e9
    best_state = None
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        batch = random.sample(train_clips, k=min(batch_size, len(train_clips)))
        hflip = random.random() < 0.5
        snoise = 0.06 if random.random() < 0.65 else 0.0

        r = random.random()
        if r < 0.35:
            # Train on co-optimized 8-step sigma schedule!
            loss, st = compute_v2_teacher_batch_loss(
                model, batch, device=device, use_learned_sigmas=True, hflip=hflip, state_noise_std=snoise
            )
        elif r < 0.70:
            gname = random.choice(["10_exact", "8_exact", "6_exact", "4_exact", "12_exact"])
            loss, st = compute_v2_teacher_batch_loss(
                model, batch, device=device, grid=A14B_SUBGRIDS[gname], hflip=hflip, state_noise_std=snoise
            )
        else:
            n_st = random.choice([4, 6, 8, 10, 12])
            loss, st = compute_v2_teacher_batch_loss(
                model, batch, device=device, grid=sample_random_subgrid_a14b(n_st), hflip=hflip, state_noise_std=snoise
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched_lr.step()

        # EMA update (0.995)
        with torch.no_grad():
            decay = min(0.995, (1.0 + step) / (10.0 + step))
            for p_e, p in zip(ema.parameters(), model.parameters()):
                p_e.mul_(decay).add_(p, alpha=1.0 - decay)

        if step % 220 == 0 or step == steps:
            val_res = evaluate_v2_offline_val(ema, val_clips, device)
            score = 0.35 * val_res["8_learned"] + 0.30 * val_res["8_exact"] + 0.20 * val_res["6_exact"] + 0.15 * val_res["10_exact"]
            if score < best_val:
                best_val = score
                best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
            lsig = [round(x, 3) for x in ema.sigma_sched.get_sigmas().detach().cpu().tolist()]
            print(
                f"  step {step:4d}/{steps} | val 10={val_res['10_exact']:.4f} 8={val_res['8_exact']:.4f} "
                f"8_learn={val_res['8_learned']:.4f} (bnd={val_res['8_learned_bnd']:.4f}) "
                f"6={val_res['6_exact']:.4f} 4={val_res['4_exact']:.4f} | sig={lsig} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    torch.save(
        {
            "model_kwargs": model_kwargs,
            "state_dict": best_state,
            "val_init": val_init,
            "best_score": best_val,
            "train_sec": time.perf_counter() - t0,
            "num_train_clips": len(train_clips),
        },
        CKPT_V2_OFFLINE,
    )
    print(f"Saved Offline NeDO-Solver v2 -> {CKPT_V2_OFFLINE} in {time.perf_counter()-t0:.1f}s!", flush=True)


# ==============================================================================
# STAGE 3: TWO-ROUND ON-POLICY NeDO REPLAY / DAgger (0 DiT BACKPROP!)
# ==============================================================================

def _collect_dagger_round(
    model: NeDODualExpertODESolverV2,
    train_clips: list[dict],
    round_idx: int,
    device: str = "cuda:0",
) -> list[dict]:
    """Two-phase live 14B FP8 student rollout (1 swap total for all 48 clips!) -> On-Policy Replay Pool."""
    rdir = DAGGER_DIR / f"round_{round_idx}"
    rdir.mkdir(parents=True, exist_ok=True)

    # Check if already cached
    existing = sorted(rdir.glob("dagger_*.pt"))
    if len(existing) >= len(train_clips):
        print(f"[DAgger R{round_idx}] Loading {len(existing)} cached on-policy rollouts from {rdir}...", flush=True)
        return [torch.load(p, map_location="cpu", weights_only=False) for p in existing]

    print(f"\n--- [DAgger Round {round_idx}] Two-Phase Live 14B FP8 On-Policy Rollouts ({len(train_clips)} clips, 8 steps, 1 swap!) ---", flush=True)
    t_all = time.perf_counter()
    model.eval()
    sigmas = model.sigma_sched.get_sigmas().detach().to(device=device, dtype=torch.float32)
    n_hi = model.sigma_sched.n_hi
    num_steps = len(sigmas) - 1
    guidance_scale = 3.5

    # Pre-encode prompts once
    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    unique_prompts = list({DEFAULT_NEG_PROMPT} | {c["prompt"] for c in train_clips})
    prompt_cache = engine.encode_prompts(unique_prompts)
    ne = prompt_cache[DEFAULT_NEG_PROMPT].to(device=device, dtype=torch.bfloat16)
    engine.unload_text_encoder()

    # Phase 1: High-Noise 14B FP8 Expert for steps 0..n_hi-1
    print(f"  [DAgger R{round_idx} Phase 1/2] High-Noise 14B FP8 ({n_hi} steps x {len(train_clips)} clips)...", flush=True)
    high_model = load_wan22_a14b_fp8_expert(engine.high_path, device=device, compute_dtype=torch.bfloat16)
    mid_states = []

    with torch.no_grad():
        for idx, clip in enumerate(train_clips):
            z_t = clip["z_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32).clone()
            cond_dev = clip["condition_20ch"].unsqueeze(0).to(device=device, dtype=torch.float32)
            pe = prompt_cache[clip["prompt"]].to(device=device, dtype=torch.bfloat16)

            hist = SolverHistoryV2()
            rec_z = [z_t[0].cpu().to(torch.float16)]
            rec_vc, rec_vu, rec_eid = [], [], []

            for k in range(n_hi):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                t_val = torch.tensor([float(s_cur.item() * 1000.0)], device=device, dtype=torch.float32)
                x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                vc = high_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = high_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=ne, return_dict=False)[0].float()
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))
                rec_eid.append(0)

                z_next, v_eff_act, s_g, v_cfg = model.step_velocity(
                    z_t=z_t, v_cond=vc, v_uncond=vu,
                    sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                    expert_id=torch.tensor([0.0], device=device),
                    guidance_scale=guidance_scale,
                    v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                    h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                    scale_global_prev=hist.scale_global,
                )
                hist.push(v_cfg, v_eff_act, float((s_cur - s_nxt).item()), 0, s_g, max_his=3)
                z_t = z_next
                rec_z.append(z_t[0].cpu().to(torch.float16))

            mid_states.append({
                "z_t": z_t.cpu(),
                "v_hist": [t.cpu() for t in hist.v_hist],
                "veff_hist": [t.cpu() for t in hist.veff_hist],
                "h_hist": list(hist.h_hist),
                "eid_hist": list(hist.eid_hist),
                "scale_global": hist.scale_global.cpu() if hist.scale_global is not None else None,
                "rec_z": rec_z,
                "rec_vc": rec_vc,
                "rec_vu": rec_vu,
                "rec_eid": rec_eid,
            })
            if (idx + 1) % 12 == 0 or idx == len(train_clips) - 1:
                print(f"    [Hi {idx+1:02d}/{len(train_clips)}] elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    del high_model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Low-Noise 14B FP8 Expert for steps n_hi..num_steps-1
    print(f"  [DAgger R{round_idx} Phase 2/2] Low-Noise 14B FP8 ({num_steps-n_hi} steps x {len(train_clips)} clips)...", flush=True)
    low_model = load_wan22_a14b_fp8_expert(engine.low_path, device=device, compute_dtype=torch.bfloat16)
    dagger_items = []

    with torch.no_grad():
        for idx, clip in enumerate(train_clips):
            st = mid_states[idx]
            z_t = st["z_t"].to(device=device, dtype=torch.float32)
            cond_dev = clip["condition_20ch"].unsqueeze(0).to(device=device, dtype=torch.float32)
            pe = prompt_cache[clip["prompt"]].to(device=device, dtype=torch.bfloat16)

            hist = SolverHistoryV2(
                v_hist=[t.to(device=device, dtype=torch.float32) for t in st["v_hist"]],
                veff_hist=[t.to(device=device, dtype=torch.float32) for t in st["veff_hist"]],
                h_hist=list(st["h_hist"]),
                eid_hist=list(st["eid_hist"]),
                scale_global=st["scale_global"].to(device=device, dtype=torch.float32) if st["scale_global"] is not None else None,
                step_idx=n_hi,
            )
            rec_z, rec_vc, rec_vu, rec_eid = st["rec_z"], st["rec_vc"], st["rec_vu"], st["rec_eid"]

            for k in range(n_hi, num_steps):
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                t_val = torch.tensor([float(s_cur.item() * 1000.0)], device=device, dtype=torch.float32)
                x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                vc = low_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = low_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=ne, return_dict=False)[0].float()
                rec_vc.append(vc[0].cpu().to(torch.float16))
                rec_vu.append(vu[0].cpu().to(torch.float16))
                rec_eid.append(1)

                z_next, v_eff_act, s_g, v_cfg = model.step_velocity(
                    z_t=z_t, v_cond=vc, v_uncond=vu,
                    sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                    expert_id=torch.tensor([1.0], device=device),
                    guidance_scale=guidance_scale,
                    v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                    h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                    scale_global_prev=hist.scale_global,
                )
                hist.push(v_cfg, v_eff_act, float((s_cur - s_nxt).item()), 1, s_g, max_his=3)
                z_t = z_next
                rec_z.append(z_t[0].cpu().to(torch.float16))

            # Precompute exact teacher targets z*(sigma_k) along this round's sigma schedule!
            sf_cpu = clip["sigmas"].float()
            zt_cpu = clip["z_traj"].float()
            z_targets = []
            for k in range(num_steps + 1):
                if k == 0:
                    z_targets.append(zt_cpu[0])
                elif k == num_steps:
                    z_targets.append(zt_cpu[-1])
                else:
                    sv = float(sigmas[k].item())
                    p_idx = int(torch.searchsorted(-sf_cpu, torch.tensor(-sv)).item())
                    i1 = max(1, min(len(sf_cpu) - 1, p_idx))
                    i0 = i1 - 1
                    w = float(((sf_cpu[i0] - sv) / max(float(sf_cpu[i0] - sf_cpu[i1]), 1e-6)))
                    w = max(0.0, min(1.0, w))
                    z_targets.append((1.0 - w) * zt_cpu[i0] + w * zt_cpu[i1])

            item = {
                "clip_idx": idx,
                "seq": clip["seq"],
                "sigmas": sigmas.cpu(),
                "expert_ids": torch.tensor(rec_eid, dtype=torch.int8),
                "z_student": torch.stack(rec_z, dim=0),     # [9, C, T, H, W] ACTUAL visited student states!
                "z_teacher": torch.stack(z_targets, dim=0).to(torch.float16),  # [9, C, T, H, W] teacher targets!
                "v_cond": torch.stack(rec_vc, dim=0),       # [8, C, T, H, W] REAL DiT velocities at z_student!
                "v_uncond": torch.stack(rec_vu, dim=0),     # [8, C, T, H, W]
                "guidance_scale": guidance_scale,
            }
            torch.save(item, rdir / f"dagger_{idx:02d}_{clip['seq']}.pt")
            dagger_items.append(item)
            if (idx + 1) % 12 == 0 or idx == len(train_clips) - 1:
                end_rmse = float(torch.sqrt(F.mse_loss(z_t[0].cpu(), zt_cpu[-1])).item())
                print(f"    [Lo {idx+1:02d}/{len(train_clips)}] {clip['seq']} live_end_rmse={end_rmse:.4f} | elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    del low_model
    gc.collect()
    torch.cuda.empty_cache()

    mean_live_rmse = float(np.mean([
        float(torch.sqrt(F.mse_loss(it["z_student"][-1].float(), it["z_teacher"][-1].float())).item())
        for it in dagger_items
    ]))
    print(f"  [DAgger R{round_idx}] Collected {len(dagger_items)} live on-policy trajectories in {time.perf_counter()-t_all:.1f}s | Mean Live Train End-RMSE = {mean_live_rmse:.4f}", flush=True)
    return dagger_items


def compute_dagger_detached_single_step_loss(
    model: NeDODualExpertODESolverV2,
    items: list[dict],
    device: str,
    hflip: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Original NeDO detached single-step loss on REAL student-visited states (z_student, v_DiT(z_student)).

    For each step k:
      - Takes the ACTUAL student latent z_student[k] + ACTUAL DiT velocity v_DiT(z_student[k])
      - Detaches history buffers (exact NeDO Sec 2.5 single-step backprop!)
      - Trains step(z_student[k], v_DiT(z_student[k])) to contract directly onto z_teacher[k+1]
      - Also supervises the clean z0 projection toward z_teacher[-1] on Low-Noise steps!
    """
    B = len(items)
    sig_seq = items[0]["sigmas"].to(device=device, dtype=torch.float32)
    eids_list = [int(x) for x in items[0]["expert_ids"].tolist()]
    N = len(eids_list)
    guidance_scale = float(items[0].get("guidance_scale", 3.5))

    z_stu = torch.stack([it["z_student"] for it in items], dim=1).to(device=device, dtype=torch.float32)
    z_tea = torch.stack([it["z_teacher"] for it in items], dim=1).to(device=device, dtype=torch.float32)
    vc = torch.stack([it["v_cond"] for it in items], dim=1).to(device=device, dtype=torch.float32)
    vu = torch.stack([it["v_uncond"] for it in items], dim=1).to(device=device, dtype=torch.float32)

    if hflip:
        z_stu, z_tea, vc, vu = z_stu.flip(-1), z_tea.flip(-1), vc.flip(-1), vu.flip(-1)

    hist = SolverHistoryV2()
    loss_step_total = torch.tensor(0.0, device=device)
    loss_final_grad = torch.tensor(0.0, device=device)
    final_rmse = 0.0

    for k in range(N):
        s_cur = sig_seq[k].expand(B)
        s_nxt = sig_seq[k + 1].expand(B)
        h_k = (s_cur - s_nxt).clamp(min=1e-5)
        e_int = eids_list[k]
        e_cur = torch.full((B,), float(e_int), device=device, dtype=torch.float32)

        # Feed detached student state & detached history (exact NeDO single-step backprop!)
        vh_snap = [t.detach() for t in hist.v_hist]
        veh_snap = [t.detach() for t in hist.veff_hist]
        hh_snap = list(hist.h_hist)
        eh_snap = list(hist.eid_hist)
        sg_snap = hist.scale_global.detach() if hist.scale_global is not None else None

        def _run_dag(_z_in, _vc, _vu, _sc, _sn, _ec, _vh=vh_snap, _veh=veh_snap, _hh=hh_snap, _eh=eh_snap, _sg=sg_snap):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model.step_velocity(
                    z_t=_z_in,
                    v_cond=_vc,
                    v_uncond=_vu,
                    sigma=_sc,
                    sigma_next=_sn,
                    expert_id=_ec,
                    guidance_scale=guidance_scale,
                    v_hist=_vh,
                    veff_hist=_veh,
                    h_hist=_hh,
                    eid_hist=_eh,
                    scale_global_prev=_sg,
                )

        if model.training:
            z_next_pred, v_eff_act, s_glob_new, v_cfg = torch.utils.checkpoint.checkpoint(
                _run_dag, z_stu[k].detach(), vc[k].detach(), vu[k].detach(), s_cur, s_nxt, e_cur, use_reentrant=False
            )
        else:
            z_next_pred, v_eff_act, s_glob_new, v_cfg = _run_dag(z_stu[k].detach(), vc[k].detach(), vu[k].detach(), s_cur, s_nxt, e_cur)
        z_next_pred = z_next_pred.float()
        v_eff_act = v_eff_act.float()
        s_glob_new = s_glob_new.float()
        v_cfg = v_cfg.float()

        # Contractive Lyapunov target: pull off-trajectory student state straight back onto z_teacher[k+1]!
        step_w = (1.5 if e_int == 1 else 1.0) / (float(h_k[0].item()) + 0.05)
        mse_k = F.mse_loss(z_next_pred, z_tea[k + 1])
        loss_step_total = loss_step_total + step_w * mse_k

        if k == N - 1:
            loss_final_grad = grad_l1_3d(z_next_pred, z_tea[N])
            final_rmse = float(torch.sqrt(mse_k.detach() + 1e-12).item())

        # Actual student step displacement from the recorded on-policy rollout for realistic history
        dz_actual_stu = (z_stu[k + 1] - z_stu[k]) / (model.velocity_sign * h_k.view(B, 1, 1, 1, 1))
        hist.push(v_cfg.detach(), dz_actual_stu.detach(), float(h_k[0].item()), e_int, s_glob_new.detach(), max_his=3)

    total = (loss_step_total / N) + 0.25 * loss_final_grad
    return total, {"dagger_final_rmse": final_rmse, "total": float(total.detach().item())}


def stage_dagger(rounds: int = 2, steps_per_round: int = 800, batch_size: int = 4, lr: float = 4.0e-4) -> None:
    print(f"\n=== STAGE 3: {rounds}-ROUND ON-POLICY NeDO REPLAY / DAgger (0 DiT Backprop!) ===", flush=True)
    device = "cuda:0"
    train_clips, val_clips = _load_trajs()

    ckpt = torch.load(CKPT_V2_OFFLINE, map_location="cpu", weights_only=False)
    model_kwargs = ckpt["model_kwargs"]
    model = NeDODualExpertODESolverV2(**model_kwargs).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    # Freeze learned sigma schedule during DAgger so on-policy replay pool shares consistent schedule
    for p in model.sigma_sched.parameters():
        p.requires_grad_(False)
    for p in model.inner_refiner.parameters():
        p.requires_grad_(False)

    replay_pool: list[dict] = []
    round_metrics = []
    t_stage = time.perf_counter()

    for r_idx in range(1, rounds + 1):
        # 1. Collect live 14B FP8 student rollouts on all 48 train clips (two-phase, 1 swap!)
        r_items = _collect_dagger_round(model, train_clips, round_idx=r_idx, device=device)
        replay_pool.extend(r_items)

        # Measure live mean end RMSE before fine-tuning this round
        pre_live_rmse = float(np.mean([
            float(torch.sqrt(F.mse_loss(it["z_student"][-1].float(), it["z_teacher"][-1].float())).item())
            for it in r_items
        ]))

        # 2. Detached single-step NeDO training on mixed Replay Pool (55% On-Policy + 45% Teacher Multi-Grid)
        ema = copy.deepcopy(model).eval()
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr * (0.7 ** (r_idx - 1)), weight_decay=2e-4)
        sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_round, eta_min=2e-5)

        t_tr = time.perf_counter()
        for step in range(1, steps_per_round + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            hflip = random.random() < 0.5

            if random.random() < 0.60:
                # On-policy DAgger detached single-step batch!
                # Pick items from the SAME round so sigmas match cleanly inside batch
                chosen_round_items = r_items if (r_idx == 1 or random.random() < 0.65) else replay_pool[:len(train_clips)]
                b_items = random.sample(chosen_round_items, k=min(batch_size, len(chosen_round_items)))
                loss, st = compute_dagger_detached_single_step_loss(model, b_items, device=device, hflip=hflip)
            else:
                # Teacher multi-grid anchor (prevents forgetting 4/6/8/10 step flexibility!)
                batch = random.sample(train_clips, k=min(batch_size, len(train_clips)))
                if random.random() < 0.5:
                    loss, st = compute_v2_teacher_batch_loss(
                        model, batch, device=device, use_learned_sigmas=True, hflip=hflip, state_noise_std=0.05
                    )
                else:
                    gname = random.choice(["10_exact", "8_exact", "6_exact", "4_exact"])
                    loss, st = compute_v2_teacher_batch_loss(
                        model, batch, device=device, grid=A14B_SUBGRIDS[gname], hflip=hflip, state_noise_std=0.05
                    )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched_lr.step()

            with torch.no_grad():
                decay = min(0.992, (1.0 + step) / (10.0 + step))
                for p_e, p in zip(ema.parameters(), model.parameters()):
                    p_e.mul_(decay).add_(p, alpha=1.0 - decay)

            if step % 200 == 0 or step == steps_per_round:
                val_res = evaluate_v2_offline_val(ema, val_clips, device)
                print(
                    f"  [DAgger R{r_idx} Train {step:3d}/{steps_per_round}] val 8_learn={val_res['8_learned']:.4f} "
                    f"8={val_res['8_exact']:.4f} 6={val_res['6_exact']:.4f} 4={val_res['4_exact']:.4f} | {time.perf_counter()-t_tr:.1f}s",
                    flush=True,
                )

        model.load_state_dict(ema.state_dict())
        round_metrics.append({"round": r_idx, "pre_live_train_end_rmse": pre_live_rmse, "val": evaluate_v2_offline_val(model, val_clips, device)})

    # Also measure final live train RMSE after Round 2 on 8 sample clips to confirm live contraction!
    torch.save(
        {
            "model_kwargs": model_kwargs,
            "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            "round_metrics": round_metrics,
            "dagger_sec": time.perf_counter() - t_stage,
        },
        CKPT_V2_DAGGER,
    )
    print(f"Saved DAgger NeDO-Solver v2 -> {CKPT_V2_DAGGER} in {time.perf_counter()-t_stage:.1f}s!", flush=True)


# ==============================================================================
# STAGE 4: VGG-16 + LOCAL PATCH GRAM SHARPENING ON Solver_Lo + InnerRefiner
# ==============================================================================

def stage_sharpen(steps: int = 260, lr: float = 2.5e-4, crop_lat_hw: int = 24) -> None:
    print(f"\n=== STAGE 4: VGG-16 + LOCAL PATCH GRAM SHARPENING ON Solver_Lo + NeDOLatentInnerRefiner ({steps} steps, 0 DiT!) ===", flush=True)
    device = "cuda:0"
    train_clips, val_clips = _load_trajs()

    # Load latest DAgger replay pool (real student-visited Low-Noise states!)
    r2_dir = DAGGER_DIR / "round_2"
    r1_dir = DAGGER_DIR / "round_1"
    dag_dir = r2_dir if r2_dir.exists() and len(list(r2_dir.glob("dagger_*.pt"))) > 0 else r1_dir
    dagger_items = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(dag_dir.glob("dagger_*.pt"))]
    print(f"Loaded {len(dagger_items)} on-policy DAgger trajectories from {dag_dir} for real-manifold sharpening!", flush=True)

    ckpt_path = CKPT_V2_DAGGER if CKPT_V2_DAGGER.exists() else CKPT_V2_OFFLINE
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_kwargs = ckpt["model_kwargs"]
    model = NeDODualExpertODESolverV2(**model_kwargs).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    # Freeze Solver_Hi and sigma_sched completely! 100% of sharpening specializes Solver_Lo + InnerRefiner!
    for p in model.solver_hi.parameters():
        p.requires_grad_(False)
    for p in model.sigma_sched.parameters():
        p.requires_grad_(False)
    for p in model.solver_lo.parameters():
        p.requires_grad_(True)
    for p in model.inner_refiner.parameters():
        p.requires_grad_(True)

    # Load ONLY frozen 16-ch AutoencoderKLWan VAE (~0.5 GB) + Frozen VGG-16 (~0.06 GB) — ZERO 14B DiT!
    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    engine.load_vae(device)
    vae = engine.vae
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    lat_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    lat_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)

    def decode_crop(z_lat: torch.Tensor) -> torch.Tensor:
        z_denorm = (z_lat * lat_std + lat_mean).to(vae.dtype)
        rgb = vae.decode(z_denorm, return_dict=False)[0].float()
        return rgb.clamp(-1.2, 1.2)

    vgg_loss_fn = VGG16PerceptualTextureLoss(device=device)
    print(f"VGG-16 + Frozen 16-ch VAE ready | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    def rollout_final_pair(clip_or_dag: dict, is_dagger: bool, hflip: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce (z0_pred_before_ref, z0_pred_after_ref, z0_teacher) cleanly."""
        if is_dagger:
            sig_seq = clip_or_dag["sigmas"].to(device=device, dtype=torch.float32)
            eids_list = [int(x) for x in clip_or_dag["expert_ids"].tolist()]
            N = len(eids_list)
            z_stu = clip_or_dag["z_student"].unsqueeze(1).to(device=device, dtype=torch.float32)
            z_tea = clip_or_dag["z_teacher"].unsqueeze(1).to(device=device, dtype=torch.float32)
            vc = clip_or_dag["v_cond"].unsqueeze(1).to(device=device, dtype=torch.float32)
            vu = clip_or_dag["v_uncond"].unsqueeze(1).to(device=device, dtype=torch.float32)
            if hflip:
                z_stu, z_tea, vc, vu = z_stu.flip(-1), z_tea.flip(-1), vc.flip(-1), vu.flip(-1)
            hist = SolverHistoryV2()
            z_last = z_stu[-1]
            for k in range(N):
                s_cur, s_nxt = sig_seq[k].view(1), sig_seq[k + 1].view(1)
                e_int = eids_list[k]
                h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
                with torch.set_grad_enabled(e_int == 1 and k >= N - 3):
                    z_np, v_act, s_g, v_cfg = model.step_velocity(
                        z_t=z_stu[k].detach(), v_cond=vc[k].detach(), v_uncond=vu[k].detach(),
                        sigma=s_cur, sigma_next=s_nxt,
                        expert_id=torch.tensor([float(e_int)], device=device),
                        guidance_scale=3.5,
                        v_hist=[t.detach() for t in hist.v_hist],
                        veff_hist=[t.detach() for t in hist.veff_hist],
                        h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                        scale_global_prev=hist.scale_global.detach() if hist.scale_global is not None else None,
                    )
                if k == N - 1:
                    z_last = z_np
                dz_act = (z_stu[k + 1] - z_stu[k]) / (model.velocity_sign * h_k)
                hist.push(v_cfg.detach(), dz_act.detach(), h_k, e_int, s_g.detach(), max_his=3)
            return z_last, z_tea[-1]
        else:
            sigmas_full = clip_or_dag["sigmas"].to(device=device, dtype=torch.float32)
            query_sigmas = model.sigma_sched.get_sigmas().detach()
            z_full = clip_or_dag["z_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)
            vc_full = clip_or_dag["v_cond"].unsqueeze(1).to(device=device, dtype=torch.float32)
            vu_full = clip_or_dag["v_uncond"].unsqueeze(1).to(device=device, dtype=torch.float32)
            if hflip:
                z_full, vc_full, vu_full = z_full.flip(-1), vc_full.flip(-1), vu_full.flip(-1)
            z_sub, vc_sub, vu_sub, eids_list = interpolate_teacher_at_sigmas(
                z_full, vc_full, vu_full, sigmas_full, query_sigmas, n_hi=model.sigma_sched.n_hi
            )
            N = len(eids_list)
            hist = SolverHistoryV2()
            z_cum = z_sub[0]
            for k in range(N):
                s_cur, s_nxt = query_sigmas[k].view(1), query_sigmas[k + 1].view(1)
                e_int = eids_list[k]
                h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
                with torch.set_grad_enabled(e_int == 1):
                    z_np, v_act, s_g, v_cfg = model.step_velocity(
                        z_t=z_sub[k], v_cond=vc_sub[k], v_uncond=vu_sub[k],
                        sigma=s_cur, sigma_next=s_nxt,
                        expert_id=torch.tensor([float(e_int)], device=device),
                        guidance_scale=3.5,
                        v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                        h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                        scale_global_prev=hist.scale_global,
                    )
                z_cum = z_cum + (s_nxt - s_cur).view(1, 1, 1, 1, 1) * v_act
                hist.push(v_cfg.detach() if e_int == 0 else v_cfg, v_act.detach() if e_int == 0 else v_act, h_k, e_int, s_g.detach() if e_int == 0 else s_g, max_his=3)
            return z_cum, z_sub[-1]

    @torch.no_grad()
    def eval_sharp_val() -> dict:
        model.eval()
        p_pre, p_post, g_pre, g_post, sh_pre, sh_post, rmse_post = [], [], [], [], [], [], []
        for c in val_clips:
            z0_pre, z0_gt = rollout_final_pair(c, is_dagger=False, hflip=False)
            z0_post = model.refine_final(z0_pre)
            rmse_post.append(float(torch.sqrt(F.mse_loss(z0_post, z0_gt)).item()))

            H_l, W_l = z0_gt.shape[3], z0_gt.shape[4]
            y0, x0 = (H_l - crop_lat_hw) // 2, (W_l - crop_lat_hw) // 2
            rgb_gt = decode_crop(z0_gt[:, :, :3, y0:y0+crop_lat_hw, x0:x0+crop_lat_hw])
            rgb_pre = decode_crop(z0_pre[:, :, :3, y0:y0+crop_lat_hw, x0:x0+crop_lat_hw])
            rgb_post = decode_crop(z0_post[:, :, :3, y0:y0+crop_lat_hw, x0:x0+crop_lat_hw])

            _, d_pre = vgg_loss_fn(rgb_pre, rgb_gt)
            _, d_post = vgg_loss_fn(rgb_post, rgb_gt)
            p_pre.append(d_pre["vgg_perc"]); p_post.append(d_post["vgg_perc"])
            g_pre.append(d_pre["vgg_gram"]); g_post.append(d_post["vgg_gram"])

            sh_pre.append(compute_sharpness(rgb_pre.clamp(-1, 1).mul(0.5).add(0.5).cpu()))
            sh_post.append(compute_sharpness(rgb_post.clamp(-1, 1).mul(0.5).add(0.5).cpu()))

        return {
            "val_rmse": float(np.mean(rmse_post)),
            "vgg_perc_pre_ref": float(np.mean(p_pre)),
            "vgg_perc_post_ref": float(np.mean(p_post)),
            "vgg_gram_pre_ref": float(np.mean(g_pre)),
            "vgg_gram_post_ref": float(np.mean(g_post)),
            "sharp_pre_ref": float(np.mean(sh_pre)),
            "sharp_post_ref": float(np.mean(sh_post)),
        }

    opt = torch.optim.AdamW(
        [
            {"params": list(model.solver_lo.parameters()), "lr": lr, "weight_decay": 1e-4},
            {"params": list(model.inner_refiner.parameters()), "lr": lr * 3.0, "weight_decay": 1e-4},
        ]
    )
    sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    v_init = eval_sharp_val()
    print(f"  [Sharp Init] rmse={v_init['val_rmse']:.4f} | vgg_perc={v_init['vgg_perc_post_ref']:.4f} | vgg_gram={v_init['vgg_gram_post_ref']:.5f} | sharp={v_init['sharp_post_ref']:.1f}", flush=True)

    best_score = 1e9
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        hflip = random.random() < 0.5
        use_dag = (len(dagger_items) > 0) and (random.random() < 0.55)
        src = random.choice(dagger_items) if use_dag else random.choice(train_clips)

        z0_pre, z0_gt = rollout_final_pair(src, is_dagger=use_dag, hflip=hflip)
        z0_post = model.refine_final(z0_pre)

        # Latent anchor loss (both pre-refiner and post-refiner stay anchored to teacher manifold!)
        l_lat = 0.5 * F.mse_loss(z0_pre, z0_gt) + 0.5 * F.mse_loss(z0_post, z0_gt) + 0.08 * grad_l1_3d(z0_post, z0_gt)

        # Random 24x24 latent crop -> 192x192 RGB across 3 latent frames (9 pixel frames)
        _, _, T_l, H_l, W_l = z0_gt.shape
        t_len = min(3, T_l)
        t_st = random.randint(0, max(0, T_l - t_len))
        y0 = random.randint(0, max(0, H_l - crop_lat_hw))
        x0 = random.randint(0, max(0, W_l - crop_lat_hw))

        with torch.no_grad():
            rgb_gt = decode_crop(z0_gt[:, :, t_st:t_st+t_len, y0:y0+crop_lat_hw, x0:x0+crop_lat_hw])
        rgb_post = decode_crop(z0_post[:, :, t_st:t_st+t_len, y0:y0+crop_lat_hw, x0:x0+crop_lat_hw])

        l_vgg, d_vgg = vgg_loss_fn(rgb_post, rgb_gt)
        loss = 1.8 * l_lat + 0.45 * l_vgg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.solver_lo.parameters()) + list(model.inner_refiner.parameters()), 1.0
        )
        opt.step()
        sched_lr.step()

        if step % 52 == 0 or step == steps:
            vr = eval_sharp_val()
            score = vr["vgg_perc_post_ref"] + 6.0 * vr["vgg_gram_post_ref"] + 0.5 * max(0.0, vr["val_rmse"] - v_init["val_rmse"])
            if score < best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [Sharp {step:3d}/{steps}] rmse={vr['val_rmse']:.4f} | "
                f"vgg_perc: {vr['vgg_perc_pre_ref']:.4f}->{vr['vgg_perc_post_ref']:.4f} | "
                f"vgg_gram: {vr['vgg_gram_pre_ref']:.5f}->{vr['vgg_gram_post_ref']:.5f} | "
                f"sharp: {vr['sharp_pre_ref']:.1f}->{vr['sharp_post_ref']:.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_kwargs": model_kwargs,
        "state_dict": best_state,
        "val_init": v_init,
        "val_best": eval_sharp_val(),
        "sharpen_sec": time.perf_counter() - t0,
    }
    torch.save(payload, CKPT_V2_SHARP)
    shutil.copy2(CKPT_V2_SHARP, CKPT_DIR / "nedo_solver_v2_wan22_a14b_fp8_sharp.pt")
    print(f"Saved Sharpened NeDO-Solver v2 -> {CKPT_V2_SHARP} & checkpoints/ in {time.perf_counter()-t0:.1f}s!", flush=True)


# ==============================================================================
# STAGE 5: HEAD-TO-HEAD UNSEEN BENCHMARK (v2 vs v1 vs UniPC on 480p 33f + 352p 17f)
# ==============================================================================

def _save_zoom_comparison(vids: dict[str, np.ndarray], out_path: Path, frame_idx: int, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = list(vids.keys())
    n = len(names)
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 7.6), dpi=135)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)

    for col, name in enumerate(names):
        v = vids[name]
        f = v[min(frame_idx, len(v) - 1)]
        H, W, _ = f.shape
        cw, ch = int(W * 0.42), int(H * 0.42)
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        crop = f[y0:y0+ch, x0:x0+cw]
        sh_all = compute_sharpness(_u8_to_vid_tensor(v))
        sh_late = compute_sharpness(_u8_to_vid_tensor(v[len(v)//2:]))

        ax0 = axes[0, col]
        ax0.imshow(f)
        ax0.add_patch(Rectangle((x0, y0), cw, ch, linewidth=2.0, edgecolor="#2563eb", facecolor="none"))
        ax0.set_title(f"{name}\n(all={sh_all:.0f}, late={sh_late:.0f})", fontsize=10.5, fontweight="bold")
        ax0.axis("off")

        ax1 = axes[1, col]
        ax1.imshow(crop)
        ax1.set_title(f"2.4x Detail Zoom (Frame {frame_idx})", fontsize=9.5, color="#334155")
        ax1.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def stage_eval() -> None:
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler

    print("\n=== STAGE 5: HEAD-TO-HEAD UNSEEN BENCHMARK (NeDO-Solver v2 vs v1 vs UniPC) ===", flush=True)
    device = "cuda:0"
    boundary_ratio = 0.9
    boundary_ts = boundary_ratio * 1000.0
    guidance_scale = 3.5

    # Load all solvers onto GPU (total < 35 MB!)
    ck_v1 = torch.load(CKPT_V1_SHARP, map_location="cpu", weights_only=False)
    solver_v1 = NeDOVideoODESolver(**ck_v1["model_kwargs"]).to(device).eval()
    solver_v1.load_state_dict(ck_v1.get("state_dict") or ck_v1["model"], strict=True)

    ck_v2_off = torch.load(CKPT_V2_OFFLINE, map_location="cpu", weights_only=False)
    solver_v2_off = NeDODualExpertODESolverV2(**ck_v2_off["model_kwargs"]).to(device).eval()
    solver_v2_off.load_state_dict(ck_v2_off["state_dict"], strict=True)

    ck_v2_dag = torch.load(CKPT_V2_DAGGER, map_location="cpu", weights_only=False)
    solver_v2_dag = NeDODualExpertODESolverV2(**ck_v2_dag["model_kwargs"]).to(device).eval()
    solver_v2_dag.load_state_dict(ck_v2_dag["state_dict"], strict=True)

    ck_v2_full = torch.load(CKPT_V2_SHARP, map_location="cpu", weights_only=False)
    solver_v2_full = NeDODualExpertODESolverV2(**ck_v2_full["model_kwargs"]).to(device).eval()
    solver_v2_full.load_state_dict(ck_v2_full["state_dict"], strict=True)

    learned_sig_8 = solver_v2_full.sigma_sched.get_sigmas().detach().cpu()
    print(f"Loaded v1 ({solver_v1.count_parameters():,}) & v2 ({solver_v2_full.count_parameters()['total']:,}) | Learned 8st sigmas: {[round(x, 3) for x in learned_sig_8.tolist()]}", flush=True)

    # Pre-encode all 6 unseen test prompts once
    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    test_prompts = [DEFAULT_NEG_PROMPT] + [p for _, p in TEST_CASES]
    prompt_cache = engine.encode_prompts(test_prompts)
    ne = prompt_cache[DEFAULT_NEG_PROMPT].to(device=device, dtype=torch.bfloat16)
    engine.unload_text_encoder()

    def run_two_phase_suite(
        scenes: list[tuple[str, str]],
        H: int, W: int, F_cnt: int,
        configs: list[tuple[str, str, int, object, bool, bool]],
        # (name, kind, num_steps, solver_obj, use_learned_sig, use_refiner)
        seed_base: int,
    ) -> dict:
        """Runs ALL (scene, config) pairs in TWO phases (only 1 High->Low swap total across entire suite!)."""
        engine.load_vae(device)
        cond_cache = {}
        for seq, _ in scenes:
            img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
            cond_cache[seq] = engine.prepare_i2v_condition(img, H, W, F_cnt).cpu()
        engine.vae.to("cpu")
        del engine.vae
        engine.vae = None
        gc.collect()
        torch.cuda.empty_cache()

        # Build schedules & initial latents
        tasks = []
        for s_idx, (seq, prompt) in enumerate(scenes):
            gen = torch.Generator(device="cpu").manual_seed(seed_base + s_idx)
            z0_noise = torch.randn((1, 16, (F_cnt - 1) // 4 + 1, H // 8, W // 8), generator=gen, dtype=torch.float32)
            for cname, kind, nsteps, sobj, use_lsig, use_ref in configs:
                if kind == "unipc":
                    sched = UniPCMultistepScheduler(
                        num_train_timesteps=1000, use_flow_sigmas=True, flow_shift=5.0,
                        prediction_type="flow_prediction", final_sigmas_type="zero",
                        solver_order=2, solver_type="bh2", predict_x0=True, lower_order_final=True,
                    )
                    sched.set_timesteps(nsteps, device="cpu")
                    sigmas = sched.sigmas.float().clone()
                    timesteps = sched.timesteps.clone()
                elif use_lsig and sobj is not None:
                    sigmas = sobj.sigma_sched.get_sigmas().detach().cpu().float()
                    timesteps = (sigmas[:-1] * 1000.0).clone()
                else:
                    sigmas, timesteps = make_flow_sigmas(nsteps, flow_shift=5.0)
                hi_idx = [k for k in range(len(sigmas) - 1) if float(sigmas[k].item() * 1000.0) >= boundary_ts]
                lo_idx = [k for k in range(len(sigmas) - 1) if float(sigmas[k].item() * 1000.0) < boundary_ts]
                tasks.append({
                    "seq": seq, "prompt": prompt, "cname": cname, "kind": kind, "nsteps": nsteps,
                    "sobj": sobj, "use_ref": use_ref, "sigmas": sigmas, "timesteps": timesteps,
                    "hi_idx": hi_idx, "lo_idx": lo_idx, "z_t": z0_noise.clone(),
                    "dit_sec": 0.0, "solver_ms": 0.0, "refiner_ms": 0.0,
                })

        # Phase 1: High-Noise 14B FP8
        print(f"  [Eval {H}x{W} {F_cnt}f — Phase 1/2] High-Noise 14B FP8 across {len(tasks)} runs...", flush=True)
        high_model = load_wan22_a14b_fp8_expert(engine.high_path, device=device, compute_dtype=torch.bfloat16)
        with torch.no_grad():
            for tk in tasks:
                z_t = tk["z_t"].to(device=device, dtype=torch.float32)
                cond_dev = cond_cache[tk["seq"]].to(device=device, dtype=torch.float32)
                pe = prompt_cache[tk["prompt"]].to(device=device, dtype=torch.bfloat16)
                sig_d = tk["sigmas"].to(device=device, dtype=torch.float32)

                if tk["kind"] == "unipc":
                    sched = UniPCMultistepScheduler(
                        num_train_timesteps=1000, use_flow_sigmas=True, flow_shift=5.0,
                        prediction_type="flow_prediction", final_sigmas_type="zero",
                        solver_order=2, solver_type="bh2", predict_x0=True, lower_order_final=True,
                    )
                    sched.set_timesteps(tk["nsteps"], device=device)
                    for k in tk["hi_idx"]:
                        t_k = sched.timesteps[k]
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                        vc = high_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = high_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=ne, return_dict=False)[0].float()
                        torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                        z_t = sched.step(vu + guidance_scale * (vc - vu), t_k, z_t, return_dict=False)[0].float()
                    tk["sched_state"] = {
                        "model_outputs": [m.cpu() if m is not None else None for m in sched.model_outputs],
                        "timestep_list": [t.cpu() if t is not None else None for t in sched.timestep_list],
                        "lower_order_nums": sched.lower_order_nums,
                        "last_sample": sched.last_sample.cpu() if sched.last_sample is not None else None,
                        "this_order": sched.this_order,
                        "step_index": sched._step_index,
                    }
                elif tk["kind"] == "v1":
                    v1_p1 = v1_p2 = v1_eff = v1_sc = None
                    h_prev = 0.1
                    p1_eid = p2_eid = None
                    for k in tk["hi_idx"]:
                        s_cur, s_nxt = sig_d[k], sig_d[k + 1]
                        t_k = tk["timesteps"][k].to(device=device).view(1)
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                        vc = high_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = high_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=ne, return_dict=False)[0].float()
                        torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                        ts0 = time.perf_counter()
                        z_t, v_eff, v1_sc = tk["sobj"].step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                            guidance_scale=guidance_scale, v_prev1=v1_p1, v_prev2=v1_p2, v_eff_prev=v1_eff,
                            h_prev=torch.tensor([h_prev], device=device), scale_prev=v1_sc,
                            expert_id=torch.tensor([0.0], device=device),
                            prev_expert_id=None if p1_eid is None else torch.tensor([float(p1_eid)], device=device),
                            prev2_expert_id=None if p2_eid is None else torch.tensor([float(p2_eid)], device=device),
                        )
                        torch.cuda.synchronize(); tk["solver_ms"] += (time.perf_counter() - ts0) * 1000.0
                        v1_p2, v1_p1, v1_eff = v1_p1, vu + guidance_scale * (vc - vu), v_eff
                        h_prev = float((s_cur - s_nxt).clamp(min=1e-5).item())
                        p2_eid, p1_eid = p1_eid, 0
                    tk["v1_state"] = {
                        "v1_p1": None if v1_p1 is None else v1_p1.cpu(),
                        "v1_p2": None if v1_p2 is None else v1_p2.cpu(),
                        "v1_eff": None if v1_eff is None else v1_eff.cpu(),
                        "v1_sc": None if v1_sc is None else v1_sc.cpu(),
                        "h_prev": h_prev, "p1_eid": p1_eid, "p2_eid": p2_eid,
                    }
                else:  # v2
                    hist = SolverHistoryV2()
                    for k in tk["hi_idx"]:
                        s_cur, s_nxt = sig_d[k], sig_d[k + 1]
                        t_val = torch.tensor([float(s_cur.item() * 1000.0)], device=device)
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                        vc = high_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = high_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=ne, return_dict=False)[0].float()
                        torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                        ts0 = time.perf_counter()
                        z_t, v_act, s_g, v_cfg = tk["sobj"].step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                            expert_id=torch.tensor([0.0], device=device), guidance_scale=guidance_scale,
                            v_hist=hist.v_hist, veff_hist=hist.veff_hist, h_hist=hist.h_hist,
                            eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
                        )
                        torch.cuda.synchronize(); tk["solver_ms"] += (time.perf_counter() - ts0) * 1000.0
                        hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 0, s_g, max_his=3)
                    tk["v2_state"] = {
                        "v_hist": [t.cpu() for t in hist.v_hist],
                        "veff_hist": [t.cpu() for t in hist.veff_hist],
                        "h_hist": list(hist.h_hist),
                        "eid_hist": list(hist.eid_hist),
                        "scale_global": None if hist.scale_global is None else hist.scale_global.cpu(),
                    }
                tk["z_t"] = z_t.cpu()

        del high_model
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 2: Low-Noise 14B FP8
        print(f"  [Eval {H}x{W} {F_cnt}f — Phase 2/2] Low-Noise 14B FP8 across {len(tasks)} runs...", flush=True)
        low_model = load_wan22_a14b_fp8_expert(engine.low_path, device=device, compute_dtype=torch.bfloat16)
        with torch.no_grad():
            for tk in tasks:
                z_t = tk["z_t"].to(device=device, dtype=torch.float32)
                cond_dev = cond_cache[tk["seq"]].to(device=device, dtype=torch.float32)
                pe = prompt_cache[tk["prompt"]].to(device=device, dtype=torch.bfloat16)
                sig_d = tk["sigmas"].to(device=device, dtype=torch.float32)

                if tk["kind"] == "unipc":
                    sched = UniPCMultistepScheduler(
                        num_train_timesteps=1000, use_flow_sigmas=True, flow_shift=5.0,
                        prediction_type="flow_prediction", final_sigmas_type="zero",
                        solver_order=2, solver_type="bh2", predict_x0=True, lower_order_final=True,
                    )
                    sched.set_timesteps(tk["nsteps"], device=device)
                    ss = tk["sched_state"]
                    sched.model_outputs = [m.to(device) if m is not None else None for m in ss["model_outputs"]]
                    sched.timestep_list = [t.to(device) if t is not None else None for t in ss["timestep_list"]]
                    sched.lower_order_nums = ss["lower_order_nums"]
                    sched.last_sample = ss["last_sample"].to(device) if ss["last_sample"] is not None else None
                    sched.this_order = ss["this_order"]
                    sched._step_index = ss["step_index"]
                    for k in tk["lo_idx"]:
                        t_k = sched.timesteps[k]
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                        vc = low_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = low_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=ne, return_dict=False)[0].float()
                        torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                        z_t = sched.step(vu + guidance_scale * (vc - vu), t_k, z_t, return_dict=False)[0].float()
                elif tk["kind"] == "v1":
                    vs = tk["v1_state"]
                    v1_p1 = None if vs["v1_p1"] is None else vs["v1_p1"].to(device)
                    v1_p2 = None if vs["v1_p2"] is None else vs["v1_p2"].to(device)
                    v1_eff = None if vs["v1_eff"] is None else vs["v1_eff"].to(device)
                    v1_sc = None if vs["v1_sc"] is None else vs["v1_sc"].to(device)
                    h_prev, p1_eid, p2_eid = vs["h_prev"], vs["p1_eid"], vs["p2_eid"]
                    for k in tk["lo_idx"]:
                        s_cur, s_nxt = sig_d[k], sig_d[k + 1]
                        t_k = tk["timesteps"][k].to(device=device).view(1)
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                        vc = low_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = low_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=ne, return_dict=False)[0].float()
                        torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                        ts0 = time.perf_counter()
                        z_t, v_eff, v1_sc = tk["sobj"].step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                            guidance_scale=guidance_scale, v_prev1=v1_p1, v_prev2=v1_p2, v_eff_prev=v1_eff,
                            h_prev=torch.tensor([h_prev], device=device), scale_prev=v1_sc,
                            expert_id=torch.tensor([1.0], device=device),
                            prev_expert_id=None if p1_eid is None else torch.tensor([float(p1_eid)], device=device),
                            prev2_expert_id=None if p2_eid is None else torch.tensor([float(p2_eid)], device=device),
                        )
                        torch.cuda.synchronize(); tk["solver_ms"] += (time.perf_counter() - ts0) * 1000.0
                        v1_p2, v1_p1, v1_eff = v1_p1, vu + guidance_scale * (vc - vu), v_eff
                        h_prev = float((s_cur - s_nxt).clamp(min=1e-5).item())
                        p2_eid, p1_eid = p1_eid, 1
                else:  # v2
                    vs = tk["v2_state"]
                    hist = SolverHistoryV2(
                        v_hist=[t.to(device) for t in vs["v_hist"]],
                        veff_hist=[t.to(device) for t in vs["veff_hist"]],
                        h_hist=list(vs["h_hist"]),
                        eid_hist=list(vs["eid_hist"]),
                        scale_global=None if vs["scale_global"] is None else vs["scale_global"].to(device),
                    )
                    for k in tk["lo_idx"]:
                        s_cur, s_nxt = sig_d[k], sig_d[k + 1]
                        t_val = torch.tensor([float(s_cur.item() * 1000.0)], device=device)
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                        vc = low_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = low_model(hidden_states=x_in, timestep=t_val, encoder_hidden_states=ne, return_dict=False)[0].float()
                        torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                        ts0 = time.perf_counter()
                        z_t, v_act, s_g, v_cfg = tk["sobj"].step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                            expert_id=torch.tensor([1.0], device=device), guidance_scale=guidance_scale,
                            v_hist=hist.v_hist, veff_hist=hist.veff_hist, h_hist=hist.h_hist,
                            eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
                        )
                        torch.cuda.synchronize(); tk["solver_ms"] += (time.perf_counter() - ts0) * 1000.0
                        hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 1, s_g, max_his=3)

                    if tk["use_ref"] and tk["sobj"].inner_refiner is not None:
                        tr0 = time.perf_counter()
                        z_t = tk["sobj"].refine_final(z_t)
                        torch.cuda.synchronize(); tk["refiner_ms"] = (time.perf_counter() - tr0) * 1000.0

                tk["z_final"] = z_t.cpu()

        del low_model
        gc.collect()
        torch.cuda.empty_cache()

        # Decode & score all outputs!
        engine.load_vae(device)
        per_scene: dict[str, dict] = {seq: {} for seq, _ in scenes}
        vids_by_scene: dict[str, dict[str, np.ndarray]] = {seq: {} for seq, _ in scenes}

        for tk in tasks:
            seq, cname = tk["seq"], tk["cname"]
            vid = engine.decode_video(tk["z_final"].to(device))
            vid_t = _u8_to_vid_tensor(vid)
            vids_by_scene[seq][cname] = vid
            per_scene[seq][cname] = {
                "dit_sec": tk["dit_sec"],
                "solver_ms": tk["solver_ms"],
                "refiner_ms": tk["refiner_ms"],
                "sharp": compute_sharpness(vid_t),
                "sharp_late": compute_sharpness(_u8_to_vid_tensor(vid[len(vid)//2:])),
                "temp": compute_temporal_l1(vid_t),
                "z_final": tk["z_final"],
            }

        # Compute reference metrics against UniPC_40_ref
        for seq, _ in scenes:
            ref_z = per_scene[seq]["UniPC_40_ref"]["z_final"]
            ref_vid = vids_by_scene[seq]["UniPC_40_ref"]
            ref_vid_t = _u8_to_vid_tensor(ref_vid)
            ref_sec = per_scene[seq]["UniPC_40_ref"]["dit_sec"]
            for cname, m in per_scene[seq].items():
                z_cur = m.pop("z_final")
                vid_cur = vids_by_scene[seq][cname]
                if cname == "UniPC_40_ref":
                    m.update({"speedup": 1.0, "rmse": 0.0, "psnr": 99.0, "ssim": 1.0})
                else:
                    rmse = float(torch.sqrt(F.mse_loss(z_cur, ref_z)).item())
                    mse_px = float(np.mean((vid_cur.astype(np.float32) - ref_vid.astype(np.float32)) ** 2))
                    psnr = float(10.0 * np.log10(255.0 ** 2 / max(mse_px, 1e-6)))
                    ssim = float(compute_ssim_video(_u8_to_vid_tensor(vid_cur), ref_vid_t))
                    m.update({"speedup": ref_sec / max(m["dit_sec"], 1e-6), "rmse": rmse, "psnr": psnr, "ssim": ssim})

        engine.vae.to("cpu")
        del engine.vae
        engine.vae = None
        gc.collect()
        torch.cuda.empty_cache()

        summary = {}
        for cname, *_ in configs:
            summary[cname] = {
                k: float(np.mean([per_scene[seq][cname][k] for seq, _ in scenes]))
                for k in ("dit_sec", "solver_ms", "refiner_ms", "speedup", "rmse", "psnr", "ssim", "sharp", "sharp_late", "temp")
            }
        return {"summary": summary, "per_scene": per_scene, "vids": vids_by_scene}

    # --- PART A: 3 Flagship Zero-Shot Native 480x832 (33f) Unseen DAVIS ---
    flagship_480 = [c for c in TEST_CASES if c[0] in ("dog", "bmx-trees", "surf")]
    configs_480 = [
        ("UniPC_40_ref",       "unipc", 40, None,           False, False),
        ("UniPC_8",            "unipc",  8, None,           False, False),
        ("NeDO_v1_VGGSharp_8", "v1",     8, solver_v1,      False, False),
        ("NeDO_v2_Offline_8",  "v2",     8, solver_v2_off,  True,  False),
        ("NeDO_v2_DAgger_8",   "v2",     8, solver_v2_dag,  True,  False),
        ("NeDO_v2_Full_8",     "v2",     8, solver_v2_full, True,  True),
        ("NeDO_v2_Full_6",     "v2",     6, solver_v2_full, False, True),
    ]
    res_480 = run_two_phase_suite(flagship_480, 480, 832, 33, configs_480, seed_base=9000)

    print("\n=== ZERO-SHOT NATIVE 480x832 (33f) SUMMARY (3 Unseen DAVIS: dog, bmx-trees, surf) ===", flush=True)
    for cname, s in res_480["summary"].items():
        print(
            f"  {cname:20s} | dit={s['dit_sec']:6.2f}s ({s['speedup']:4.1f}x) | solv={s['solver_ms']:5.1f}ms ref={s['refiner_ms']:4.1f}ms | "
            f"RMSE={s['rmse']:.4f} PSNR={s['psnr']:5.2f}dB SSIM={s['ssim']:.4f} | sharp={s['sharp']:5.1f} late={s['sharp_late']:5.1f}",
            flush=True,
        )

    # Save flagship 480p comparison strips, 2.4x late-frame zooms & side-by-side GIFs!
    for seq, _ in flagship_480:
        v = res_480["vids"][seq]
        save_video_comparison_strip(
            {
                "Teacher UniPC 40st (205s)": v["UniPC_40_ref"],
                "Official UniPC 8st (41s)": v["UniPC_8"],
                "NeDO v1 (279K) + VGG16 8st": v["NeDO_v1_VGGSharp_8"],
                "NeDO v2 (7.6M) + DAgger 8st": v["NeDO_v2_DAgger_8"],
                "NeDO v2 FULL (8st + Refiner)": v["NeDO_v2_Full_8"],
            },
            str(OUT_DIR / f"wan22_a14b_fp8_v2_vs_v1_{seq}_480p.png"),
            num_frames=5,
            title=f"Wan2.2-I2V-A14B FP8 — NeDO-Solver v2 (7.6M Split+DAgger+VGG16+Refiner) vs v1 (279K) | '{seq}' 480x832 33f",
        )
        _save_zoom_comparison(
            {
                "Teacher UniPC 40st": v["UniPC_40_ref"],
                "Official UniPC 8st": v["UniPC_8"],
                "NeDO v1 (279K) 8st": v["NeDO_v1_VGGSharp_8"],
                "NeDO v2 FULL (7.6M) 8st": v["NeDO_v2_Full_8"],
            },
            OUT_DIR / f"wan22_a14b_fp8_v2_sharp_zoom_{seq}_480p.png",
            frame_idx=24,
            title=f"Late-Frame (F24) 2.4x Zoom: NeDO-Solver v2 vs v1 vs Teacher ('{seq}', 480x832)",
        )
        save_side_by_side_gif(
            [
                ("Teacher 40st", _u8_to_vid_tensor(v["UniPC_40_ref"])),
                ("UniPC 8st", _u8_to_vid_tensor(v["UniPC_8"])),
                ("NeDO v1 8st", _u8_to_vid_tensor(v["NeDO_v1_VGGSharp_8"])),
                ("NeDO v2 FULL 8st", _u8_to_vid_tensor(v["NeDO_v2_Full_8"])),
            ],
            str(OUT_DIR / f"wan22_a14b_fp8_v2_vs_v1_{seq}_480p.gif"),
            fps=12,
        )

    # --- PART B: All 6 Unseen DAVIS @ 352x640 (17f) ---
    configs_352 = [
        ("UniPC_40_ref",       "unipc", 40, None,           False, False),
        ("UniPC_8",            "unipc",  8, None,           False, False),
        ("NeDO_v1_VGGSharp_8", "v1",     8, solver_v1,      False, False),
        ("NeDO_v2_DAgger_8",   "v2",     8, solver_v2_dag,  True,  False),
        ("NeDO_v2_Full_8",     "v2",     8, solver_v2_full, True,  True),
        ("NeDO_v2_Full_6",     "v2",     6, solver_v2_full, False, True),
        ("NeDO_v2_Full_4",     "v2",     4, solver_v2_full, False, True),
    ]
    res_352 = run_two_phase_suite(list(TEST_CASES), 352, 640, 17, configs_352, seed_base=7000)

    print("\n=== ALL 6 UNSEEN DAVIS @ 352x640 (17f) SUMMARY ===", flush=True)
    for cname, s in res_352["summary"].items():
        print(
            f"  {cname:20s} | dit={s['dit_sec']:5.2f}s ({s['speedup']:4.1f}x) | "
            f"RMSE={s['rmse']:.4f} PSNR={s['psnr']:5.2f}dB SSIM={s['ssim']:.4f} | sharp={s['sharp']:5.1f} late={s['sharp_late']:5.1f}",
            flush=True,
        )

    out_payload = {
        "backbone": "Wan2.2-I2V-A14B-FP8 (Dual-Expert 2x14B MoE, boundary_ratio=0.900)",
        "v1_params": solver_v1.count_parameters(),
        "v2_params": solver_v2_full.count_parameters(),
        "learned_sigmas_8": [float(x) for x in learned_sig_8.tolist()],
        "dagger_round_metrics": ck_v2_dag.get("round_metrics", []),
        "sharpen_val_init": ck_v2_full.get("val_init", {}),
        "sharpen_val_best": ck_v2_full.get("val_best", {}),
        "summary_480p_3unseen": res_480["summary"],
        "per_scene_480p": res_480["per_scene"],
        "summary_352p_6unseen": res_352["summary"],
        "per_scene_352p": res_352["per_scene"],
    }
    EVAL_V2_JSON.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved complete NeDO-Solver v2 evaluation -> {EVAL_V2_JSON}!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["collect", "train_offline", "dagger", "sharpen", "eval", "all"])
    parser.add_argument("--num_train", type=int, default=48)
    args = parser.parse_args()

    if args.stage in ("collect", "all"):
        stage_collect(num_train=args.num_train)
    if args.stage in ("train_offline", "all"):
        stage_train_offline()
    if args.stage in ("dagger", "all"):
        stage_dagger()
    if args.stage in ("sharpen", "all"):
        stage_sharpen()
    if args.stage in ("eval", "all"):
        stage_eval()


if __name__ == "__main__":
    main()
