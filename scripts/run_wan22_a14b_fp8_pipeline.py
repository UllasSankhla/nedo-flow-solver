"""End-to-End Wan2.2-I2V-A14B FP8 Dual-Expert 14B MoE + NeDO-Solver (1-Bit Expert-Switch Gate)
+ Final-Step Perceptual Sharpening Pipeline.

Stages:
  1. smoke   : Load both 14B FP8 experts, verify zero-missing-key Blackwell FP8 execution & visual quality.
  2. collect : Two-phase (1 swap total!) 40-step Official Dual-Expert UniPC trajectories (16 train + 4 val DAVIS at 352x640, 17f).
  3. train   : Offline multi-grid training of NeDO-Solver (+1-bit expert-switch gate) AND No-Gate ablation (~90s each).
  4. sharpen : Final-Step Perceptual Sharpening fine-tune through frozen 16-ch AutoencoderKLWan VAE (~2.5 min, 0 DiT calls!).
  5. eval    : Unseen DAVIS benchmark (6 unseen at 352x640 + 3 flagship zero-shot native 480x832 33f) comparing:
               UniPC 40st Ref vs UniPC low-step vs NeDO-NoGate vs NeDO+Gate (no sharp) vs NeDO+Gate+PerceptualSharp.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.ode_solver import NeDOVideoODESolver, make_flow_sigmas
from nedo_diff.video_viz import save_video_comparison_strip
from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, DEFAULT_SHARED_WAN_DIR, Wan22A14BFP8Engine
from scripts.collect_wan22_i2v_trajectories import TEST_CASES, TRAIN_CASES, VAL_CASES
from scripts.eval_nedo_solver import compute_sharpness, compute_ssim_video, compute_temporal_l1, save_side_by_side_gif


DAVIS_ROOT = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
TRAJ_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_fp8_trajs")
OUT_DIR = Path("/mnt/disk2/deflow/outputs")
CKPT_GATE = OUT_DIR / "nedo_solver_wan22_a14b_fp8_ckpt.pt"
CKPT_NOGATE = OUT_DIR / "nedo_solver_wan22_a14b_fp8_nogate_ckpt.pt"
CKPT_SHARP = OUT_DIR / "nedo_solver_wan22_a14b_fp8_sharp_ckpt.pt"
EVAL_JSON = OUT_DIR / "nedo_solver_wan22_a14b_fp8_eval.json"

# Exact sub-indices of the 40-step Wan2.2-I2V-A14B teacher grid (flow_shift=5.0, boundary_ratio=0.900 -> idx 0..14 High, 15..39 Low)
A14B_SUBGRIDS = {
    "10_exact": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40],  # 4 High + 6 Low
    "8_exact":  [0, 5, 10, 15, 20, 25, 30, 35, 40],         # 3 High + 5 Low
    "6_exact":  [0, 7, 13, 20, 27, 33, 40],                 # 3 High + 3 Low
    "4_exact":  [0, 10, 20, 30, 40],                        # 2 High + 2 Low
    "12_exact": [0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37, 40],
}


def sample_random_subgrid_a14b(num_steps: int, total_steps: int = 40) -> list[int]:
    """Sample a random N-step subgrid of [0..40] guaranteed to include both High (<15) and Low (>=15) steps."""
    for _ in range(20):
        u = torch.sort(torch.rand(num_steps - 1)).values
        p = random.uniform(0.82, 1.28)
        pts = (u.pow(p) * (total_steps - 1)).round().long().tolist()
        grid = [0]
        for x in pts:
            x = max(grid[-1] + 1, min(total_steps - (num_steps - len(grid)), int(x)))
            grid.append(x)
        grid.append(total_steps)
        if any(g < 15 for g in grid[:-1]) and any(g >= 15 for g in grid[:-1]):
            return grid
    return A14B_SUBGRIDS.get(f"{num_steps}_exact", A14B_SUBGRIDS["8_exact"])


def stage_smoke(placement: str = "dual_gpu") -> None:
    print(f"\n=== STAGE 1: SMOKE TEST Wan2.2-I2V-A14B FP8 ({placement}) ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = Wan22A14BFP8Engine(placement=placement)
    engine.load_experts()
    engine.load_vae()

    seq, prompt = TEST_CASES[0]
    embs = engine.encode_prompts([prompt, DEFAULT_NEG_PROMPT])
    pe, ne = embs[prompt], embs[DEFAULT_NEG_PROMPT]
    engine.unload_text_encoder()

    H, W, F_cnt = 352, 640, 17
    img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
    cond_20ch = engine.prepare_i2v_condition(img, H, W, F_cnt)

    gen = torch.Generator(device=engine.primary_device).manual_seed(42)
    z_init = torch.randn((1, 16, (F_cnt - 1) // 4 + 1, H // 8, W // 8), generator=gen, device=engine.primary_device, dtype=torch.float32)

    out10 = engine.sample_baseline(
        solver_kind="unipc",
        prompt_embeds=pe,
        neg_embeds=ne,
        z_init=z_init,
        condition_20ch=cond_20ch,
        num_steps=10,
        flow_shift=5.0,
        guidance_scale=3.5,
    )
    vid = engine.decode_video(out10["latent"])
    print(
        f"[Smoke] 10-step Dual-Expert FP8 UniPC OK! total={out10['total_sec']:.2f}s "
        f"(dit={out10['dit_sec']:.2f}s, swap={out10['swap_sec']:.2f}s) | vid={vid.shape} min={vid.min()} max={vid.max()}",
        flush=True,
    )
    save_video_comparison_strip(
        {"Wan2.2-I2V-A14B FP8 Dual-Expert Smoke (UniPC 10st, 352x640)": vid},
        str(OUT_DIR / "wan22_a14b_fp8_smoke_strip.png"),
        num_frames=5,
        title="Wan2.2-I2V-A14B FP8 Native Blackwell Smoke Test (dog, boundary_ratio=0.900)",
    )
    print(f"Saved {OUT_DIR / 'wan22_a14b_fp8_smoke_strip.png'}", flush=True)


def stage_collect(num_train: int = 16) -> None:
    """Two-phase zero-waste collector on RTX 5090 (1 single swap across all 20 clips!).

    Phase 1: Load High-Noise 14B FP8 on RTX 5090 -> run steps 0..14 (t >= 900) for all clips.
    Phase 2: Unload High-Noise, load Low-Noise 14B FP8 on RTX 5090 -> run steps 15..39 (t < 900) for all clips.
    Result: Pure RTX 5090 Blackwell FP8 speed (~0.56s/NFE), 0 swaps per clip, <15 GB peak VRAM!
    """
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler
    from nedo_diff.wan22_a14b_fp8_engine import load_wan22_a14b_fp8_expert

    print(f"\n=== STAGE 2: TWO-PHASE 40-STEP A14B FP8 TEACHER COLLECTION ({num_train} train + 4 val) ===", flush=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    H, W, F_cnt = 352, 640, 17
    num_steps = 40
    flow_shift = 5.0
    guidance_scale = 3.5
    boundary_ratio = 0.9
    boundary_ts = boundary_ratio * 1000.0
    device = "cuda:0"

    selected_train = TRAIN_CASES[:num_train]
    all_specs = (
        [("train", i, seq, prompt, 5000 + i) for i, (seq, prompt) in enumerate(selected_train)]
        + [("val", i, seq, prompt, 6000 + i) for i, (seq, prompt) in enumerate(VAL_CASES)]
    )
    todo = [s for s in all_specs if not (TRAJ_DIR / f"{s[0]}_{s[1]:02d}_{s[2]}.pt").exists()]
    if not todo:
        print("All trajectories already exist! Skipping collection.", flush=True)
        return

    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    all_prompts = [DEFAULT_NEG_PROMPT] + [p for _, _, _, p, _ in todo]
    print(f"Pre-encoding {len(all_prompts)} UMT5-XXL prompts on GPU...", flush=True)
    prompt_cache = engine.encode_prompts(all_prompts)
    ne = prompt_cache[DEFAULT_NEG_PROMPT].to(device=device, dtype=torch.bfloat16)
    engine.unload_text_encoder()

    # Pre-encode all Frame-0 I2V conditions with 16-ch VAE, then unload VAE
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
    print(f"40-step schedule (flow_shift={flow_shift}): {len(hi_steps)} High-Noise steps + {len(lo_steps)} Low-Noise steps", flush=True)

    # Hold per-clip intermediate state in CPU RAM (only ~18 MB per clip -> 360 MB total!)
    states = {}
    t_all = time.perf_counter()

    # --- PHASE 1: High-Noise 14B FP8 Expert on RTX 5090 ---
    print(f"\n[Phase 1/2] Loading High-Noise 14B FP8 -> {device} for {len(todo)} clips ({len(hi_steps)} steps each)...", flush=True)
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

            # Move UniPC internal buffers to CPU to preserve EXACT scheduler continuity across boundary!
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
            print(f"  [Hi {c_idx+1:02d}/{len(todo)}] {split}_{idx:02d}_{seq} ({len(hi_steps)}st) in {time.perf_counter()-t0:.1f}s | elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    del high_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- PHASE 2: Low-Noise 14B FP8 Expert on RTX 5090 ---
    print(f"\n[Phase 2/2] Loading Low-Noise 14B FP8 -> {device} for {len(todo)} clips ({len(lo_steps)} steps each)...", flush=True)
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
            print(f"  [Lo {c_idx+1:02d}/{len(todo)}] Saved {fname} ({len(lo_steps)}st) in {time.perf_counter()-t0:.1f}s | elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    del low_model
    gc.collect()
    torch.cuda.empty_cache()

    meta = {
        "model": "Wan2.2-I2V-A14B-FP8 (Dual-Expert 2x14B MoE)",
        "num_steps": num_steps,
        "flow_shift": flow_shift,
        "boundary_ratio": boundary_ratio,
        "guidance_scale": guidance_scale,
        "height": H,
        "width": W,
        "num_frames": F_cnt,
        "z_dim": 16,
        "sigmas": sigmas.tolist(),
        "timesteps": timesteps.tolist(),
        "train_cases": selected_train,
        "val_cases": VAL_CASES,
        "test_cases": TEST_CASES,
    }
    (TRAJ_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Two-phase A14B FP8 collection complete in {time.perf_counter()-t_all:.1f}s!", flush=True)


def grad_l1_3d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1])
    dy = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    dt = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    return dx + dy + dt


def compute_a14b_batch_loss(
    model: NeDOVideoODESolver,
    clips: list[dict],
    grid: list[int],
    device: str,
    guidance_scale: float = 3.5,
    hflip: bool = False,
    state_noise_std: float = 0.0,
    return_final_latents: bool = False,
):
    B = len(clips)
    N = len(grid) - 1
    sigmas_full = clips[0]["sigmas"].to(device=device, dtype=torch.float32)
    eids_full = clips[0]["expert_ids"].to(device=device, dtype=torch.float32)

    z_sub = torch.stack([c["z_traj"][grid] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    vc_sub = torch.stack([c["v_cond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    vu_sub = torch.stack([c["v_uncond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)

    if hflip:
        z_sub = z_sub.flip(-1)
        vc_sub = vc_sub.flip(-1)
        vu_sub = vu_sub.flip(-1)

    v_prev1 = v_prev2 = v_eff_prev = h_prev = scale_prev = p1_eid = p2_eid = None
    z_cum = z_sub[0]
    loss_step_total = torch.tensor(0.0, device=device)
    loss_cum_mid = torch.tensor(0.0, device=device)
    loss_grad = torch.tensor(0.0, device=device)
    boundary_err = 0.0
    z_last_step = z_sub[0]

    for k in range(N):
        s_cur = sigmas_full[grid[k]].expand(B)
        s_nxt = sigmas_full[grid[k + 1]].expand(B)
        h_k = (s_cur - s_nxt).clamp(min=1e-5)
        e_cur = eids_full[grid[k]].expand(B)

        z_in = z_sub[k]
        if state_noise_std > 0.0 and k > 0:
            z_in = z_in + (state_noise_std * float(h_k[0].item())) * torch.randn_like(z_in)

        vc = vc_sub[k]
        vu = vu_sub[k]
        v_cfg = vu + guidance_scale * (vc - vu)

        z_next_pred, v_eff, scale_new = model.step_velocity(
            z_t=z_in,
            v_cond=vc,
            v_uncond=vu,
            sigma=s_cur,
            sigma_next=s_nxt,
            guidance_scale=guidance_scale,
            v_prev1=v_prev1,
            v_prev2=v_prev2,
            v_eff_prev=v_eff_prev,
            h_prev=h_prev,
            scale_prev=scale_prev,
            expert_id=e_cur,
            prev_expert_id=p1_eid,
            prev2_expert_id=p2_eid,
        )

        crossed = (p1_eid is not None) and (float(e_cur[0].item()) != float(p1_eid[0].item()))
        b_mult = 1.8 if crossed else 1.0
        step_w = b_mult / (float(h_k[0].item()) + 0.04)
        step_mse = F.mse_loss(z_next_pred, z_sub[k + 1])
        loss_step_total = loss_step_total + step_w * step_mse
        if crossed:
            boundary_err = float(torch.sqrt(step_mse.detach() + 1e-12).item())

        dsigma = (s_nxt - s_cur).view(B, 1, 1, 1, 1)
        z_cum = z_cum + dsigma * v_eff
        if k >= N // 2:
            loss_cum_mid = loss_cum_mid + F.mse_loss(z_cum, z_sub[k + 1])

        if k == N - 1:
            z_last_step = z_next_pred
            loss_grad = grad_l1_3d(z_next_pred, z_sub[N]) + grad_l1_3d(z_cum, z_sub[N])

        v_prev2 = v_prev1
        v_prev1 = v_cfg
        v_eff_prev = v_eff
        h_prev = h_k
        scale_prev = scale_new
        p2_eid = p1_eid
        p1_eid = e_cur

    loss_step_avg = loss_step_total / N
    loss_cum_end = F.mse_loss(z_cum, z_sub[N])
    loss_cum_mid = loss_cum_mid / max(N - N // 2, 1)

    total = loss_step_avg + 0.65 * loss_cum_end + 0.25 * loss_cum_mid + 0.14 * loss_grad
    stats = {
        "total": float(total.item()),
        "cum_rmse": float(torch.sqrt(loss_cum_end.detach() + 1e-12).item()),
        "boundary_rmse": boundary_err,
    }
    if return_final_latents:
        return total, stats, z_cum, z_last_step, z_sub[N]
    return total, stats


def _train_one_solver(
    train_clips: list[dict],
    val_clips: list[dict],
    use_expert_gate: bool,
    save_path: Path,
    steps: int = 1200,
    batch_size: int = 4,
    lr: float = 1.8e-3,
    device: str = "cuda:0",
) -> dict:
    tag = "ExpertGate" if use_expert_gate else "NoGate"
    print(f"\n--- Training Wan2.2-I2V-A14B FP8 NeDO-Solver [{tag}] (steps={steps}) ---", flush=True)
    torch.manual_seed(42)
    random.seed(42)

    model_kwargs = dict(
        latent_channels=16,
        hidden_channels=40,
        mid_channels=56,
        cond_dim=48,
        use_3d_unet=True,
        use_spatial_scale=True,
        use_cfg_decomp=True,
        use_expert_gate=use_expert_gate,
        velocity_sign=-1.0,
    )
    model = NeDOVideoODESolver(**model_kwargs).to(device)
    print(f"[{tag}] Params: {model.count_parameters():,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.04)

    def eval_val():
        model.eval()
        res = {}
        with torch.no_grad():
            for gname in ["10_exact", "8_exact", "6_exact", "4_exact"]:
                _, st = compute_a14b_batch_loss(model, val_clips, A14B_SUBGRIDS[gname], device)
                res[gname] = st["cum_rmse"]
                res[f"{gname}_bnd"] = st["boundary_rmse"]
        model.train()
        return res

    init_val = eval_val()
    print(
        f"[{tag}] Init (Euler) Val RMSE: 10st={init_val['10_exact']:.4f} (bnd={init_val['10_exact_bnd']:.4f}) | "
        f"8st={init_val['8_exact']:.4f} | 6st={init_val['6_exact']:.4f} | 4st={init_val['4_exact']:.4f}",
        flush=True,
    )

    best_score = 1e9
    best_state = None
    best_val = init_val
    t0 = time.perf_counter()

    for it in range(1, steps + 1):
        batch = random.sample(train_clips, k=min(batch_size, len(train_clips)))
        if random.random() < 0.55:
            grid = A14B_SUBGRIDS[random.choice(["10_exact", "8_exact", "6_exact", "4_exact", "12_exact"])]
        else:
            grid = sample_random_subgrid_a14b(random.choice([4, 5, 6, 7, 8, 9, 10, 12]), total_steps=40)

        hflip = random.random() < 0.5
        noise_std = 0.03 if it > steps // 3 else 0.0

        opt.zero_grad(set_to_none=True)
        loss, _ = compute_a14b_batch_loss(model, batch, grid, device, hflip=hflip, state_noise_std=noise_std)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        if it % 200 == 0 or it == steps:
            v = eval_val()
            score = 0.30 * v["10_exact"] + 0.30 * v["8_exact"] + 0.25 * v["6_exact"] + 0.15 * v["4_exact"]
            if score < best_score:
                best_score = score
                best_val = v
                best_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            print(
                f"[{tag}] it={it:4d}/{steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"val 10st={v['10_exact']:.4f} (bnd={v['10_exact_bnd']:.4f}) | "
                f"8st={v['8_exact']:.4f} | 6st={v['6_exact']:.4f} | 4st={v['4_exact']:.4f} | best={best_score:.4f}",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    torch.save(
        {
            "model_kwargs": model_kwargs,
            "model": best_state,
            "init_val": init_val,
            "best_val": best_val,
            "train_sec": train_sec,
            "subgrids": A14B_SUBGRIDS,
            "backbone": "Wan2.2-I2V-A14B-FP8",
            "boundary_ratio": 0.9,
            "flow_shift": 5.0,
            "guidance_scale": 3.5,
        },
        save_path,
    )
    print(f"[{tag}] Saved checkpoint -> {save_path} ({train_sec:.1f}s)", flush=True)
    return {"init_val": init_val, "best_val": best_val, "train_sec": train_sec, "params": model.count_parameters()}


def stage_train() -> None:
    print("\n=== STAGE 3: TRAIN Wan2.2-I2V-A14B FP8 NeDO-SOLVER (+1-BIT EXPERT GATE vs NO-GATE ABLATION) ===", flush=True)
    train_clips = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(TRAJ_DIR.glob("train_*.pt"))]
    val_clips = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(TRAJ_DIR.glob("val_*.pt"))]
    print(f"Loaded {len(train_clips)} train + {len(val_clips)} val A14B FP8 trajectories", flush=True)

    res_gate = _train_one_solver(train_clips, val_clips, use_expert_gate=True, save_path=CKPT_GATE, steps=1200)
    res_nogate = _train_one_solver(train_clips, val_clips, use_expert_gate=False, save_path=CKPT_NOGATE, steps=1200)

    ckpt_dir = Path("/mnt/disk2/deflow/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    link_path = ckpt_dir / "nedo_solver_wan22_a14b_fp8_16ch.pt"
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(CKPT_GATE)

    print("\n=== OFFLINE VAL ABLATION SUMMARY (4 Held-Out DAVIS Scenes) ===", flush=True)
    for g in ["10_exact", "8_exact", "6_exact", "4_exact"]:
        e0 = res_gate["init_val"][g]
        ng = res_nogate["best_val"][g]
        eg = res_gate["best_val"][g]
        b0 = res_gate["init_val"][f"{g}_bnd"]
        bng = res_nogate["best_val"][f"{g}_bnd"]
        beg = res_gate["best_val"][f"{g}_bnd"]
        print(
            f"  {g:8s}: Euler={e0:.4f} (bnd={b0:.4f}) -> NoGate={ng:.4f} (bnd={bng:.4f}) -> "
            f"ExpertGate={eg:.4f} (bnd={beg:.4f})",
            flush=True,
        )


def _rgb_perceptual_sharpening_loss(pred_rgb: torch.Tensor, tgt_rgb: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Differentiable Multi-Scale Pixel-Space Perceptual & High-Frequency Edge Sharpening Loss.

    Operates on decoded RGB video crops [B, 3, T, H, W] in [-1, 1]:
      1. Charbonnier RGB fidelity loss (preserves exact color & luminance)
      2. Multi-scale Sobel gradient + Laplacian high-frequency edge L1 (1x & 2x scales)
      3. 2D FFT high-frequency amplitude spectrum L1 (restores fine fur, grass, water micro-textures)
      4. Asymmetric anti-blur energy term ReLU(||Lap(tgt)|| - ||Lap(pred)||) (discourages MSE smoothing)
      5. Temporal edge-delta L1 (ensures sharpened micro-textures stay temporally steady without flicker)
    """
    B, C, T, H, W = pred_rgb.shape
    p = pred_rgb.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W).float()
    g = tgt_rgb.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W).float()

    # 1. Charbonnier RGB pixel fidelity
    l_charb = torch.sqrt((p - g).pow(2) + 1e-6).mean()

    # Fixed Sobel + Laplacian filters (applied to luma channel Y = 0.299R + 0.587G + 0.114B)
    w_luma = torch.tensor([0.299, 0.587, 0.114], device=p.device, dtype=p.dtype).view(1, 3, 1, 1)
    py = (p * w_luma).sum(dim=1, keepdim=True)
    gy = (g * w_luma).sum(dim=1, keepdim=True)

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=p.device, dtype=p.dtype).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=p.device, dtype=p.dtype).view(1, 1, 3, 3)

    l_edge = torch.tensor(0.0, device=p.device)
    l_energy = torch.tensor(0.0, device=p.device)
    cur_p, cur_g = py, gy
    for sc_w in (1.0, 0.5):
        px = F.conv2d(cur_p, sobel_x, padding=1)
        gx = F.conv2d(cur_g, sobel_x, padding=1)
        py_g = F.conv2d(cur_p, sobel_y, padding=1)
        gy_g = F.conv2d(cur_g, sobel_y, padding=1)
        pl = F.conv2d(cur_p, lap_k, padding=1)
        gl = F.conv2d(cur_g, lap_k, padding=1)
        l_edge = l_edge + sc_w * (F.l1_loss(px, gx) + F.l1_loss(py_g, gy_g) + 1.4 * F.l1_loss(pl, gl))
        # Anti-blur energy & variance matching: match teacher high-frequency Laplacian crispness without overshooting
        l_energy = l_energy + sc_w * (
            1.8 * F.relu(gl.abs().mean() - pl.abs().mean())
            + 0.6 * F.relu(gl.std() - pl.std())
        )
        cur_p = F.avg_pool2d(cur_p, 2)
        cur_g = F.avg_pool2d(cur_g, 2)

    # 3. 2D High-Frequency FFT log-magnitude spectrum loss (weighted toward mid/high spatial frequencies!)
    fp_c = torch.view_as_real(torch.fft.rfft2(py.squeeze(1), norm="ortho"))
    fg_c = torch.view_as_real(torch.fft.rfft2(gy.squeeze(1), norm="ortho"))
    fp = torch.sqrt(fp_c[..., 0].pow(2) + fp_c[..., 1].pow(2) + 1e-8)
    fg = torch.sqrt(fg_c[..., 0].pow(2) + fg_c[..., 1].pow(2) + 1e-8)
    fy = torch.fft.fftfreq(H, device=p.device, dtype=p.dtype)[:, None]
    fx = torch.fft.rfftfreq(W, device=p.device, dtype=p.dtype)[None, :]
    hf_w = (1.0 + 3.0 * torch.sqrt(fx * fx + fy * fy)).unsqueeze(0)  # upweight high spatial frequencies!
    l_fft = (hf_w * (torch.log1p(fp) - torch.log1p(fg)).abs()).mean()

    # 4. Temporal edge consistency (frame-to-frame Laplacian delta)
    pl_vid = F.conv2d(py, lap_k, padding=1).view(B, T, 1, H, W)
    gl_vid = F.conv2d(gy, lap_k, padding=1).view(B, T, 1, H, W)
    if T > 1:
        l_temp_edge = F.l1_loss(pl_vid[:, 1:] - pl_vid[:, :-1], gl_vid[:, 1:] - gl_vid[:, :-1])
    else:
        l_temp_edge = torch.tensor(0.0, device=p.device)

    total = 0.25 * l_charb + 0.65 * l_edge + 0.55 * l_fft + 0.90 * l_energy + 0.30 * l_temp_edge
    return total, {
        "charb": float(l_charb.item()),
        "edge": float(l_edge.item()),
        "fft": float(l_fft.item()),
        "energy": float(l_energy.item()),
    }


def stage_sharpen(steps: int = 200, lr: float = 1.5e-4) -> None:
    """STAGE 4: Final-Step Perceptual Sharpening through Frozen 16-ch AutoencoderKLWan VAE.

    Zero 14B DiT weights are loaded! Only the frozen VAE decoder (~0.5 GB bf16) + 279K NeDO-Solver
    run on GPU. Gradients flow from decoded RGB high-frequency edge/FFT/perceptual losses through
    the frozen VAE directly into NeDO-Solver's final denoising step (0 ms extra inference cost!).
    """
    apply_diffusers_compat()
    from diffusers import AutoencoderKLWan

    print(f"\n=== STAGE 4: FINAL-STEP PERCEPTUAL SHARPENING (Frozen 16-ch VAE, {steps} steps) ===", flush=True)
    device = "cuda:0"
    torch.manual_seed(123)
    random.seed(123)

    train_clips = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(TRAJ_DIR.glob("train_*.pt"))]
    val_clips = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(TRAJ_DIR.glob("val_*.pt"))]

    ck = torch.load(CKPT_GATE, map_location="cpu", weights_only=False)
    model = NeDOVideoODESolver(**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model"])
    model.train()

    # Load frozen 16-ch VAE decoder in bfloat16 + frozen VGG-16 Perceptual & Patch Gram Texture Loss!
    from nedo_diff.perceptual_loss import VGG16PerceptualTextureLoss
    vgg_loss = VGG16PerceptualTextureLoss(device=device)
    vae = AutoencoderKLWan.from_pretrained(DEFAULT_SHARED_WAN_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae.eval()
    vae.requires_grad_(False)
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)

    def decode_crop(z_norm: torch.Tensor) -> torch.Tensor:
        z_denorm = (z_norm * std + mean).to(torch.bfloat16)
        return vae.decode(z_denorm, return_dict=False)[0].float()

    # Pre-decode teacher RGB center crops for validation measurement
    crop_h, crop_w = 24, 24  # 24x24 latent -> 192x192 RGB across 3 latent frames (9 RGB frames)!

    def eval_sharp_val():
        model.eval()
        lat_rmses, vgg_percs, vgg_grams, px_sharps = [], [], [], []
        with torch.no_grad():
            for gname in ["8_exact", "6_exact"]:
                _, st, z_cum, _, z_tgt = compute_a14b_batch_loss(
                    model, val_clips, A14B_SUBGRIDS[gname], device, return_final_latents=True
                )
                lat_rmses.append(st["cum_rmse"])
                H_l, W_l = z_cum.shape[3], z_cum.shape[4]
                y0, x0 = (H_l - crop_h) // 2, (W_l - crop_w) // 2
                for bi in range(z_cum.shape[0]):
                    p_rgb = decode_crop(z_cum[bi:bi+1, :, 1:4, y0:y0+crop_h, x0:x0+crop_w])
                    g_rgb = decode_crop(z_tgt[bi:bi+1, :, 1:4, y0:y0+crop_h, x0:x0+crop_w])
                    _, pst = vgg_loss(p_rgb, g_rgb)
                    vgg_percs.append(pst["vgg_perc"])
                    vgg_grams.append(pst["vgg_gram"])
                    p01 = ((p_rgb + 1.0) * 0.5).clamp(0.0, 1.0).cpu()
                    px_sharps.append(compute_sharpness(p01))
        model.train()
        return {
            "val_rmse": float(np.mean(lat_rmses)),
            "val_edge_l1": float(np.mean(vgg_percs)),
            "val_gram_l1": float(np.mean(vgg_grams)),
            "val_sharp": float(np.mean(px_sharps)),
        }

    init_m = eval_sharp_val()
    print(
        f"[VGG16-PerceptualSharp] Init: val_rmse={init_m['val_rmse']:.4f} | "
        f"vgg_perc={init_m['val_edge_l1']:.4f} | vgg_gram={init_m['val_gram_l1']:.5f} | val_sharp={init_m['val_sharp']:.1f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    best_score = init_m["val_edge_l1"] + 5.0 * init_m["val_gram_l1"] + 0.5 * init_m["val_rmse"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_m = init_m
    t0 = time.perf_counter()

    for it in range(1, steps + 1):
        clip = random.choice(train_clips)
        grid = A14B_SUBGRIDS[random.choice(["10_exact", "8_exact", "6_exact", "4_exact"])]
        hflip = random.random() < 0.5

        opt.zero_grad(set_to_none=True)
        loss_lat, _, z_cum, z_last, z_tgt = compute_a14b_batch_loss(
            model, [clip], grid, device, hflip=hflip, state_noise_std=0.0, return_final_latents=True
        )

        # Random 24x24 latent spatial crop (192x192 RGB) x 3 generated latent frames (t=1..3 -> 9 RGB frames)
        H_l, W_l = z_cum.shape[3], z_cum.shape[4]
        y0 = random.randint(0, H_l - crop_h)
        x0 = random.randint(0, W_l - crop_w)
        t_start = random.choice([0, 1, 2])
        z_p_crop = z_cum[:, :, t_start:t_start+3, y0:y0+crop_h, x0:x0+crop_w]
        z_l_crop = z_last[:, :, t_start:t_start+3, y0:y0+crop_h, x0:x0+crop_w]
        z_g_crop = z_tgt[:, :, t_start:t_start+3, y0:y0+crop_h, x0:x0+crop_w]

        with torch.no_grad():
            rgb_tgt = decode_crop(z_g_crop)
        rgb_pred_cum = decode_crop(z_p_crop)
        rgb_pred_last = decode_crop(z_l_crop)

        loss_perc_cum, _ = vgg_loss(rgb_pred_cum, rgb_tgt)
        loss_perc_last, _ = vgg_loss(rgb_pred_last, rgb_tgt)
        loss_perc = 0.65 * loss_perc_cum + 0.35 * loss_perc_last

        # Joint objective: preserve latent trajectory fidelity while sharpening full-frame micro-textures via VGG-16 + Patch Gram!
        total = 1.0 * loss_lat + 0.85 * loss_perc
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if it % 40 == 0 or it == steps:
            vm = eval_sharp_val()
            score = vm["val_edge_l1"] + 0.8 * vm["val_gram_l1"] + 0.5 * vm["val_rmse"]
            if score < best_score:
                best_score = score
                best_m = vm
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[VGG16-PerceptualSharp] it={it:3d}/{steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"val_rmse={vm['val_rmse']:.4f} | vgg_perc={vm['val_edge_l1']:.4f} | "
                f"vgg_gram={vm['val_gram_l1']:.5f} | val_sharp={vm['val_sharp']:.1f}",
                flush=True,
            )

    sharp_sec = time.perf_counter() - t0
    torch.save(
        {
            **ck,
            "model": best_state,
            "perceptual_sharp_init": init_m,
            "perceptual_sharp_best": best_m,
            "perceptual_sharp_sec": sharp_sec,
            "perceptual_sharpened": True,
        },
        CKPT_SHARP,
    )
    ckpt_dir = Path("/mnt/disk2/deflow/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    link_path = ckpt_dir / "nedo_solver_wan22_a14b_fp8_16ch_sharp.pt"
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(CKPT_SHARP)
    print(f"[PerceptualSharp] Saved sharpened checkpoint -> {CKPT_SHARP} ({sharp_sec:.1f}s)", flush=True)

    del vae
    gc.collect()
    torch.cuda.empty_cache()


def _save_zoom_detail_strip(
    vids_dict: dict[str, np.ndarray],
    out_path: Path,
    frame_idx: int,
    title: str,
) -> None:
    """Save a crisp full-frame + 2.5x center-zoom micro-texture comparison strip (without vs with Perceptual Sharpening)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(vids_dict.keys())
    ncols = len(names)
    fig, axes = plt.subplots(2, ncols, figsize=(3.4 * ncols, 5.4), gridspec_kw={"hspace": 0.24, "wspace": 0.06})
    if ncols == 1:
        axes = axes[:, None]
    for c, name in enumerate(names):
        fr = vids_dict[name][frame_idx]
        H, W, _ = fr.shape
        ch, cw = int(H * 0.42), int(W * 0.42)
        y0, x0 = (H - ch) // 2, (W - cw) // 2
        crop = fr[y0:y0+ch, x0:x0+cw]
        # Draw highlight box on top row
        boxed = fr.copy()
        cv2.rectangle(boxed, (x0, y0), (x0 + cw, y0 + ch), (37, 99, 235), 3)
        axes[0, c].imshow(boxed)
        axes[0, c].set_title(name, fontsize=9.5, fontweight="bold", pad=6, color="#0f172a")
        axes[0, c].axis("off")
        axes[1, c].imshow(crop)
        axes[1, c].set_title(f"2.4x Detail Zoom (Frame {frame_idx})", fontsize=8.5, color="#334155", pad=4)
        axes[1, c].axis("off")
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99, color="#0f172a")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.02)
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def _run_two_phase_jobs(
    jobs: list[dict],
    high_path: str,
    low_path: str,
    prompt_cache: dict[str, torch.Tensor],
    ne_cpu: torch.Tensor,
    solvers: dict[str, NeDOVideoODESolver],
    device: str = "cuda:0",
) -> None:
    """Execute a list of 14B FP8 MoE video jobs in TWO pure RTX 5090 phases (1 High load + 1 Low load = 0 swap waste!).

    Each job dict has:
      key, prompt, z_init (cpu f32), cond_20ch (cpu f32), kind ('unipc'|'euler'|'nedo'),
      solver_key (optional), sigmas (cpu f32), timesteps (cpu), guidance_scale, num_steps.
    Populates job['latent'] (cpu f32) and job['dit_sec'] (float).
    """
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler
    from nedo_diff.ode_solver import SolverHistory
    from nedo_diff.wan22_a14b_fp8_engine import load_wan22_a14b_fp8_expert

    boundary_ts = 900.0
    ne = ne_cpu.to(device=device, dtype=torch.bfloat16)

    def _make_unipc(num_steps: int):
        sc = UniPCMultistepScheduler(
            num_train_timesteps=1000, use_flow_sigmas=True, flow_shift=5.0,
            prediction_type="flow_prediction", final_sigmas_type="zero",
            solver_order=2, solver_type="bh2", predict_x0=True, lower_order_final=True,
        )
        sc.set_timesteps(num_steps, device=device)
        return sc

    # --- PHASE 1: High-Noise 14B FP8 Expert (t >= 900) ---
    print(f"[TwoPhaseEval] Phase 1/2: Loading High-Noise 14B FP8 for {len(jobs)} jobs...", flush=True)
    hi_model = load_wan22_a14b_fp8_expert(high_path, device=device, compute_dtype=torch.bfloat16)

    with torch.no_grad():
        for ji, job in enumerate(jobs):
            sig = job["sigmas"].to(device=device, dtype=torch.float32)
            ts = job["timesteps"].to(device=device)
            n_st = len(ts)
            z_t = job["z_init"].to(device=device, dtype=torch.float32).clone()
            cond_dev = job["cond_20ch"].to(device=device, dtype=torch.float32)
            pe = prompt_cache[job["prompt"]].to(device=device, dtype=torch.bfloat16)
            gs = job["guidance_scale"]

            sched = _make_unipc(n_st) if job["kind"] == "unipc" else None
            hist = SolverHistory() if job["kind"] == "nedo" else None
            solver = solvers[job["solver_key"]] if job["kind"] == "nedo" else None

            hi_sec = 0.0
            split_k = n_st
            for k in range(n_st):
                t_k = ts[k]
                if float(t_k.item()) < boundary_ts:
                    split_k = k
                    break
                x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                vc = hi_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = hi_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=ne, return_dict=False)[0].float()
                torch.cuda.synchronize(device)
                hi_sec += time.perf_counter() - t0

                v_cfg = vu + gs * (vc - vu)
                if job["kind"] == "unipc":
                    z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
                elif job["kind"] == "euler":
                    z_t = z_t + (sig[k + 1] - sig[k]) * v_cfg
                else:
                    eid = torch.tensor([0.0], device=device)
                    p1 = None if hist.prev_expert_id is None else torch.tensor([float(hist.prev_expert_id)], device=device)
                    p2 = None if hist.prev2_expert_id is None else torch.tensor([float(hist.prev2_expert_id)], device=device)
                    z_t, v_eff, sc_n = solver.step_velocity(
                        z_t=z_t, v_cond=vc, v_uncond=vu, sigma=sig[k].view(1), sigma_next=sig[k + 1].view(1),
                        guidance_scale=gs, v_prev1=hist.v_prev1, v_prev2=hist.v_prev2, v_eff_prev=hist.v_eff_prev,
                        h_prev=torch.tensor([hist.h_prev], device=device), scale_prev=hist.scale,
                        expert_id=eid, prev_expert_id=p1, prev2_expert_id=p2,
                    )
                    hist.v_prev2, hist.v_prev1, hist.v_eff_prev = hist.v_prev1, v_cfg, v_eff
                    hist.h_prev = float((sig[k] - sig[k + 1]).item())
                    hist.scale = sc_n
                    hist.prev2_expert_id, hist.prev_expert_id = hist.prev_expert_id, 0

            job["_z_mid"] = z_t.cpu()
            job["_split_k"] = split_k
            job["_hi_sec"] = hi_sec
            if sched is not None:
                job["_sched_state"] = {
                    "model_outputs": [m.cpu() if m is not None else None for m in sched.model_outputs],
                    "timestep_list": [t.cpu() if t is not None else None for t in sched.timestep_list],
                    "lower_order_nums": sched.lower_order_nums,
                    "last_sample": sched.last_sample.cpu() if sched.last_sample is not None else None,
                    "this_order": sched.this_order,
                    "step_index": sched._step_index,
                }
            if hist is not None:
                job["_hist_state"] = {
                    "v_prev1": hist.v_prev1.cpu() if hist.v_prev1 is not None else None,
                    "v_prev2": hist.v_prev2.cpu() if hist.v_prev2 is not None else None,
                    "v_eff_prev": hist.v_eff_prev.cpu() if hist.v_eff_prev is not None else None,
                    "h_prev": hist.h_prev,
                    "scale": hist.scale.cpu() if hist.scale is not None else None,
                    "prev_expert_id": hist.prev_expert_id,
                    "prev2_expert_id": hist.prev2_expert_id,
                }
            if (ji + 1) % 10 == 0 or ji == len(jobs) - 1:
                print(f"  [Hi {ji+1:3d}/{len(jobs)}] last={job['key']} hi_sec={hi_sec:.2f}s", flush=True)

    del hi_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- PHASE 2: Low-Noise 14B FP8 Expert (t < 900) ---
    print(f"[TwoPhaseEval] Phase 2/2: Loading Low-Noise 14B FP8 for {len(jobs)} jobs...", flush=True)
    lo_model = load_wan22_a14b_fp8_expert(low_path, device=device, compute_dtype=torch.bfloat16)

    with torch.no_grad():
        for ji, job in enumerate(jobs):
            sig = job["sigmas"].to(device=device, dtype=torch.float32)
            ts = job["timesteps"].to(device=device)
            n_st = len(ts)
            z_t = job.pop("_z_mid").to(device=device, dtype=torch.float32)
            cond_dev = job["cond_20ch"].to(device=device, dtype=torch.float32)
            pe = prompt_cache[job["prompt"]].to(device=device, dtype=torch.bfloat16)
            gs = job["guidance_scale"]
            split_k = job.pop("_split_k")

            sched = None
            if job["kind"] == "unipc":
                sched = _make_unipc(n_st)
                ss = job.pop("_sched_state")
                sched.model_outputs = [m.to(device) if m is not None else None for m in ss["model_outputs"]]
                sched.timestep_list = [t.to(device) if t is not None else None for t in ss["timestep_list"]]
                sched.lower_order_nums = ss["lower_order_nums"]
                sched.last_sample = ss["last_sample"].to(device) if ss["last_sample"] is not None else None
                sched.this_order = ss["this_order"]
                sched._step_index = ss["step_index"]

            hist = None
            solver = None
            if job["kind"] == "nedo":
                hs = job.pop("_hist_state")
                hist = SolverHistory(
                    v_prev1=hs["v_prev1"].to(device) if hs["v_prev1"] is not None else None,
                    v_prev2=hs["v_prev2"].to(device) if hs["v_prev2"] is not None else None,
                    v_eff_prev=hs["v_eff_prev"].to(device) if hs["v_eff_prev"] is not None else None,
                    h_prev=hs["h_prev"],
                    scale=hs["scale"].to(device) if hs["scale"] is not None else None,
                    prev_expert_id=hs["prev_expert_id"],
                    prev2_expert_id=hs["prev2_expert_id"],
                )
                solver = solvers[job["solver_key"]]

            lo_sec = 0.0
            for k in range(split_k, n_st):
                t_k = ts[k]
                x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                vc = lo_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = lo_model(hidden_states=x_in, timestep=t_k.view(1), encoder_hidden_states=ne, return_dict=False)[0].float()
                torch.cuda.synchronize(device)
                lo_sec += time.perf_counter() - t0

                v_cfg = vu + gs * (vc - vu)
                if job["kind"] == "unipc":
                    z_t = sched.step(v_cfg, t_k, z_t, return_dict=False)[0].float()
                elif job["kind"] == "euler":
                    z_t = z_t + (sig[k + 1] - sig[k]) * v_cfg
                else:
                    eid = torch.tensor([1.0], device=device)
                    p1 = None if hist.prev_expert_id is None else torch.tensor([float(hist.prev_expert_id)], device=device)
                    p2 = None if hist.prev2_expert_id is None else torch.tensor([float(hist.prev2_expert_id)], device=device)
                    z_t, v_eff, sc_n = solver.step_velocity(
                        z_t=z_t, v_cond=vc, v_uncond=vu, sigma=sig[k].view(1), sigma_next=sig[k + 1].view(1),
                        guidance_scale=gs, v_prev1=hist.v_prev1, v_prev2=hist.v_prev2, v_eff_prev=hist.v_eff_prev,
                        h_prev=torch.tensor([hist.h_prev], device=device), scale_prev=hist.scale,
                        expert_id=eid, prev_expert_id=p1, prev2_expert_id=p2,
                    )
                    hist.v_prev2, hist.v_prev1, hist.v_eff_prev = hist.v_prev1, v_cfg, v_eff
                    hist.h_prev = float((sig[k] - sig[k + 1]).item())
                    hist.scale = sc_n
                    hist.prev2_expert_id, hist.prev_expert_id = hist.prev_expert_id, 1

            job["latent"] = z_t.cpu()
            job["dit_sec"] = job.pop("_hi_sec") + lo_sec
            if (ji + 1) % 10 == 0 or ji == len(jobs) - 1:
                print(f"  [Lo {ji+1:3d}/{len(jobs)}] last={job['key']} total_dit={job['dit_sec']:.2f}s", flush=True)

    del lo_model
    gc.collect()
    torch.cuda.empty_cache()


def stage_eval() -> None:
    """STAGE 5: Zero-Swap Two-Phase Unseen DAVIS Benchmark (6 Unseen @ 352x640 + 3 Flagship Zero-Shot @ Native 480x832, 33f)."""
    print("\n=== STAGE 5: TWO-PHASE UNSEEN DAVIS BENCHMARK (A14B FP8 MoE + Gate Ablation + Perceptual Sharpening) ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    ck_gate = torch.load(CKPT_GATE, map_location="cpu", weights_only=False)
    solver_gate = NeDOVideoODESolver(**ck_gate["model_kwargs"]).to(device).eval()
    solver_gate.load_state_dict(ck_gate["model"])

    ck_nogate = torch.load(CKPT_NOGATE, map_location="cpu", weights_only=False)
    solver_nogate = NeDOVideoODESolver(**ck_nogate["model_kwargs"]).to(device).eval()
    solver_nogate.load_state_dict(ck_nogate["model"])

    ck_sharp = torch.load(CKPT_SHARP, map_location="cpu", weights_only=False)
    solver_sharp = NeDOVideoODESolver(**ck_sharp["model_kwargs"]).to(device).eval()
    solver_sharp.load_state_dict(ck_sharp["model"])
    solvers = {"gate": solver_gate, "nogate": solver_nogate, "sharp": solver_sharp}

    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    all_prompts = [DEFAULT_NEG_PROMPT] + [p for _, p in TEST_CASES]
    prompt_cache = engine.encode_prompts(all_prompts)
    ne_cpu = prompt_cache[DEFAULT_NEG_PROMPT]
    engine.unload_text_encoder()

    # Pre-encode all Frame-0 I2V conditions for both 352p (6 scenes) & 480p (3 flagship scenes), then free VAE during DiT run
    engine.load_vae(device)
    Ha, Wa, Fa = 352, 640, 17
    Hb, Wb, Fb = 480, 832, 33
    flagship = [c for c in TEST_CASES if c[0] in ("dog", "bmx-trees", "surf")]
    cond_a, cond_b = {}, {}
    for seq, _ in TEST_CASES:
        img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
        cond_a[seq] = engine.prepare_i2v_condition(img, Ha, Wa, Fa).cpu()
        if seq in ("dog", "bmx-trees", "surf"):
            cond_b[seq] = engine.prepare_i2v_condition(img, Hb, Wb, Fb).cpu()
    engine.vae.to("cpu")
    torch.cuda.empty_cache()

    sig40, ts40 = make_flow_sigmas(40, flow_shift=5.0)
    sig10, ts10 = make_flow_sigmas(10, flow_shift=5.0)
    sig8, ts8 = make_flow_sigmas(8, flow_shift=5.0)
    sig6, ts6 = make_flow_sigmas(6, flow_shift=5.0)
    sig4, ts4 = make_flow_sigmas(4, flow_shift=5.0)
    g10, g8, g6, g4 = A14B_SUBGRIDS["10_exact"], A14B_SUBGRIDS["8_exact"], A14B_SUBGRIDS["6_exact"], A14B_SUBGRIDS["4_exact"]
    gs = 3.5

    methods_a = [
        "UniPC_40_ref",
        "UniPC_10", "Euler_10", "NeDO_Gate_10", "NeDO_Sharp_10",
        "UniPC_8", "NeDO_Gate_8", "NeDO_Sharp_8",
        "UniPC_6", "NeDO_NoGate_6", "NeDO_Gate_6", "NeDO_Sharp_6",
        "UniPC_4", "NeDO_Gate_4", "NeDO_Sharp_4",
    ]
    methods_b = ["UniPC_40_ref", "UniPC_6", "NeDO_NoGate_6", "NeDO_Gate_6", "NeDO_Sharp_6", "NeDO_Gate_8", "NeDO_Sharp_8"]

    spec_map = {
        "UniPC_40_ref": ("unipc", None, sig40, ts40),
        "UniPC_10": ("unipc", None, sig10, ts10),
        "Euler_10": ("euler", None, sig10, ts10),
        "NeDO_Gate_10": ("nedo", "gate", sig40[g10], ts40[g10[:-1]]),
        "NeDO_Sharp_10": ("nedo", "sharp", sig40[g10], ts40[g10[:-1]]),
        "UniPC_8": ("unipc", None, sig8, ts8),
        "NeDO_Gate_8": ("nedo", "gate", sig40[g8], ts40[g8[:-1]]),
        "NeDO_Sharp_8": ("nedo", "sharp", sig40[g8], ts40[g8[:-1]]),
        "UniPC_6": ("unipc", None, sig6, ts6),
        "NeDO_NoGate_6": ("nedo", "nogate", sig40[g6], ts40[g6[:-1]]),
        "NeDO_Gate_6": ("nedo", "gate", sig40[g6], ts40[g6[:-1]]),
        "NeDO_Sharp_6": ("nedo", "sharp", sig40[g6], ts40[g6[:-1]]),
        "UniPC_4": ("unipc", None, sig4, ts4),
        "NeDO_Gate_4": ("nedo", "gate", sig40[g4], ts40[g4[:-1]]),
        "NeDO_Sharp_4": ("nedo", "sharp", sig40[g4], ts40[g4[:-1]]),
    }

    jobs_all = []
    # Queue Part A (6 unseen scenes @ 352x640, 17f)
    for s_idx, (seq, prompt) in enumerate(TEST_CASES):
        gen = torch.Generator(device="cpu").manual_seed(7000 + s_idx)
        z_init = torch.randn((1, 16, (Fa - 1) // 4 + 1, Ha // 8, Wa // 8), generator=gen, dtype=torch.float32)
        for m in methods_a:
            kind, sk, sig, ts = spec_map[m]
            jobs_all.append(dict(
                part="A", seq=seq, method=m, key=f"A:{seq}:{m}", prompt=prompt,
                z_init=z_init, cond_20ch=cond_a[seq], kind=kind, solver_key=sk,
                sigmas=sig, timesteps=ts, guidance_scale=gs,
            ))
    # Queue Part B (3 flagship unseen scenes zero-shot @ native 480x832, 33f)
    for s_idx, (seq, prompt) in enumerate(flagship):
        gen = torch.Generator(device="cpu").manual_seed(8000 + s_idx)
        z_init = torch.randn((1, 16, (Fb - 1) // 4 + 1, Hb // 8, Wb // 8), generator=gen, dtype=torch.float32)
        for m in methods_b:
            kind, sk, sig, ts = spec_map[m]
            jobs_all.append(dict(
                part="B", seq=seq, method=m, key=f"B:{seq}:{m}", prompt=prompt,
                z_init=z_init, cond_20ch=cond_b[seq], kind=kind, solver_key=sk,
                sigmas=sig, timesteps=ts, guidance_scale=gs,
            ))

    # Execute ALL 111 jobs in 1 single High-Noise load + 1 single Low-Noise load on RTX 5090!
    _run_two_phase_jobs(jobs_all, engine.high_path, engine.low_path, prompt_cache, ne_cpu, solvers, device=device)

    # Index outputs and bring VAE back to GPU for fast decoding & metrics
    by_key = {j["key"]: j for j in jobs_all}
    engine.vae.to(device=device, dtype=torch.float32)

    agg_a = {m: {"dit_sec": [], "rmse": [], "psnr": [], "ssim": [], "sharp": [], "temp": []} for m in methods_a}
    per_scene_a = {}
    for seq, _ in TEST_CASES:
        per_scene_a[seq] = {}
        z_ref = by_key[f"A:{seq}:UniPC_40_ref"]["latent"].float()
        ref_u8 = engine.decode_video(z_ref)
        ref_f = torch.from_numpy(ref_u8).float().permute(3, 0, 1, 2) / 255.0
        for m in methods_a:
            j = by_key[f"A:{seq}:{m}"]
            z_m = j["latent"].float()
            rmse = float(torch.sqrt(F.mse_loss(z_m, z_ref) + 1e-12).item()) if m != "UniPC_40_ref" else 0.0
            if m == "UniPC_40_ref":
                vf, psnr, ssim = ref_f, 99.0, 1.0
            else:
                vu8 = engine.decode_video(z_m)
                vf = torch.from_numpy(vu8).float().permute(3, 0, 1, 2) / 255.0
                psnr = float(-10.0 * np.log10(max(float(F.mse_loss(vf, ref_f).item()), 1e-10)))
                ssim = float(compute_ssim_video(vf.unsqueeze(0), ref_f.unsqueeze(0)))
            sharp = float(compute_sharpness(vf.unsqueeze(0)))
            temp = float(compute_temporal_l1(vf.unsqueeze(0)))
            agg_a[m]["dit_sec"].append(j["dit_sec"])
            agg_a[m]["rmse"].append(rmse)
            agg_a[m]["psnr"].append(psnr)
            agg_a[m]["ssim"].append(ssim)
            agg_a[m]["sharp"].append(sharp)
            agg_a[m]["temp"].append(temp)
            per_scene_a[seq][m] = dict(dit_sec=j["dit_sec"], rmse=rmse, psnr=psnr, ssim=ssim, sharp=sharp, temp=temp)

    agg_b = {m: {"dit_sec": [], "rmse": [], "psnr": [], "ssim": [], "sharp": [], "temp": []} for m in methods_b}
    per_scene_b = {}
    for seq, _ in flagship:
        per_scene_b[seq] = {}
        z_ref = by_key[f"B:{seq}:UniPC_40_ref"]["latent"].float()
        vids_u8, vids_f = {}, {}
        vids_u8["UniPC_40_ref"] = engine.decode_video(z_ref)
        vids_f["UniPC_40_ref"] = torch.from_numpy(vids_u8["UniPC_40_ref"]).float().permute(3, 0, 1, 2) / 255.0
        for m in methods_b:
            j = by_key[f"B:{seq}:{m}"]
            z_m = j["latent"].float()
            rmse = float(torch.sqrt(F.mse_loss(z_m, z_ref) + 1e-12).item()) if m != "UniPC_40_ref" else 0.0
            if m == "UniPC_40_ref":
                vf, psnr, ssim = vids_f["UniPC_40_ref"], 99.0, 1.0
            else:
                vids_u8[m] = engine.decode_video(z_m)
                vf = torch.from_numpy(vids_u8[m]).float().permute(3, 0, 1, 2) / 255.0
                vids_f[m] = vf
                psnr = float(-10.0 * np.log10(max(float(F.mse_loss(vf, vids_f["UniPC_40_ref"]).item()), 1e-10)))
                ssim = float(compute_ssim_video(vf.unsqueeze(0), vids_f["UniPC_40_ref"].unsqueeze(0)))
            sharp = float(compute_sharpness(vf.unsqueeze(0)))
            temp = float(compute_temporal_l1(vf.unsqueeze(0)))
            agg_b[m]["dit_sec"].append(j["dit_sec"])
            agg_b[m]["rmse"].append(rmse)
            agg_b[m]["psnr"].append(psnr)
            agg_b[m]["ssim"].append(ssim)
            agg_b[m]["sharp"].append(sharp)
            agg_b[m]["temp"].append(temp)
            per_scene_b[seq][m] = dict(dit_sec=j["dit_sec"], rmse=rmse, psnr=psnr, ssim=ssim, sharp=sharp, temp=temp)

        strip_rows = {
            f"Official UniPC 40st Ref ({per_scene_b[seq]['UniPC_40_ref']['dit_sec']:.1f}s, sharp={per_scene_b[seq]['UniPC_40_ref']['sharp']:.0f})": vids_u8["UniPC_40_ref"],
            f"Official UniPC 6st ({per_scene_b[seq]['UniPC_6']['dit_sec']:.1f}s, {per_scene_b[seq]['UniPC_6']['psnr']:.2f} dB, sharp={per_scene_b[seq]['UniPC_6']['sharp']:.0f})": vids_u8["UniPC_6"],
            f"NeDO-NoGate 6st ({per_scene_b[seq]['NeDO_NoGate_6']['dit_sec']:.1f}s, {per_scene_b[seq]['NeDO_NoGate_6']['psnr']:.2f} dB, sharp={per_scene_b[seq]['NeDO_NoGate_6']['sharp']:.0f})": vids_u8["NeDO_NoGate_6"],
            f"NeDO+ExpertGate 6st — NO Sharp ({per_scene_b[seq]['NeDO_Gate_6']['dit_sec']:.1f}s, {per_scene_b[seq]['NeDO_Gate_6']['psnr']:.2f} dB, sharp={per_scene_b[seq]['NeDO_Gate_6']['sharp']:.0f})": vids_u8["NeDO_Gate_6"],
            f"NeDO+ExpertGate 6st — WITH Perceptual Sharp ({per_scene_b[seq]['NeDO_Sharp_6']['dit_sec']:.1f}s, {per_scene_b[seq]['NeDO_Sharp_6']['psnr']:.2f} dB, sharp={per_scene_b[seq]['NeDO_Sharp_6']['sharp']:.0f})": vids_u8["NeDO_Sharp_6"],
            f"NeDO+ExpertGate 8st — WITH Perceptual Sharp ({per_scene_b[seq]['NeDO_Sharp_8']['dit_sec']:.1f}s, {per_scene_b[seq]['NeDO_Sharp_8']['psnr']:.2f} dB, sharp={per_scene_b[seq]['NeDO_Sharp_8']['sharp']:.0f})": vids_u8["NeDO_Sharp_8"],
        }
        save_video_comparison_strip(
            strip_rows,
            str(OUT_DIR / f"wan22_a14b_fp8_unseen_{seq}_480p.png"),
            num_frames=5,
            title=f"Wan2.2-I2V-A14B FP8 14B MoE (Unseen DAVIS '{seq}', 480x832 33f, boundary=0.900)",
        )
        _save_zoom_detail_strip(
            {
                f"Teacher UniPC 40st\n(sharp={per_scene_b[seq]['UniPC_40_ref']['sharp']:.0f})": vids_u8["UniPC_40_ref"],
                f"UniPC 6st\n(sharp={per_scene_b[seq]['UniPC_6']['sharp']:.0f})": vids_u8["UniPC_6"],
                f"NeDO+Gate 6st (NO Sharp)\n(sharp={per_scene_b[seq]['NeDO_Gate_6']['sharp']:.0f})": vids_u8["NeDO_Gate_6"],
                f"NeDO+Gate 6st (WITH Sharp)\n(sharp={per_scene_b[seq]['NeDO_Sharp_6']['sharp']:.0f})": vids_u8["NeDO_Sharp_6"],
            },
            OUT_DIR / f"wan22_a14b_fp8_sharp_zoom_{seq}_480p.png",
            frame_idx=16,
            title=f"Final-Step Perceptual Sharpening Micro-Texture Comparison — 14B FP8 MoE ('{seq}', 480x832)",
        )
        save_side_by_side_gif(
            [
                (f"UniPC 40st Ref ({per_scene_b[seq]['UniPC_40_ref']['dit_sec']:.1f}s)", vids_f["UniPC_40_ref"].unsqueeze(0)),
                (f"UniPC 6st ({per_scene_b[seq]['UniPC_6']['dit_sec']:.1f}s)", vids_f["UniPC_6"].unsqueeze(0)),
                (f"NeDO 6st NoSharp ({per_scene_b[seq]['NeDO_Gate_6']['dit_sec']:.1f}s)", vids_f["NeDO_Gate_6"].unsqueeze(0)),
                (f"NeDO 6st +Sharp ({per_scene_b[seq]['NeDO_Sharp_6']['dit_sec']:.1f}s)", vids_f["NeDO_Sharp_6"].unsqueeze(0)),
            ],
            OUT_DIR / f"wan22_a14b_fp8_unseen_{seq}_480p.gif",
            fps=8,
        )

    def _summarize(agg_d, ref_key):
        ref_s = float(np.mean(agg_d[ref_key]["dit_sec"]))
        out = {}
        for m, d in agg_d.items():
            dm = float(np.mean(d["dit_sec"]))
            out[m] = {
                "dit_sec": dm,
                "speedup": ref_s / max(dm, 1e-6),
                "rmse": float(np.mean(d["rmse"])),
                "psnr": float(np.mean(d["psnr"])),
                "ssim": float(np.mean(d["ssim"])),
                "sharp": float(np.mean(d["sharp"])),
                "temp": float(np.mean(d["temp"])),
            }
        return out

    sum_a = _summarize(agg_a, "UniPC_40_ref")
    sum_b = _summarize(agg_b, "UniPC_40_ref")

    print("\n================ PART A SUMMARY: 6 UNSEEN SCENES @ 352x640 (17f) ================", flush=True)
    for m, sm in sum_a.items():
        print(f"  {m:16s} | dit={sm['dit_sec']:5.2f}s ({sm['speedup']:4.1f}x) | RMSE={sm['rmse']:.4f} | PSNR={sm['psnr']:5.2f} dB | SSIM={sm['ssim']:.3f} | sharp={sm['sharp']:.1f}", flush=True)

    print("\n================ PART B SUMMARY: 3 FLAGSHIP UNSEEN SCENES @ ZERO-SHOT 480x832 (33f) ================", flush=True)
    for m, sm in sum_b.items():
        print(f"  {m:16s} | dit={sm['dit_sec']:6.2f}s ({sm['speedup']:4.1f}x) | RMSE={sm['rmse']:.4f} | PSNR={sm['psnr']:5.2f} dB | SSIM={sm['ssim']:.3f} | sharp={sm['sharp']:.1f}", flush=True)

    payload = {
        "backbone": "Wan2.2-I2V-A14B-FP8 (Dual-Expert 2x14B MoE, boundary_ratio=0.900)",
        "placement": "Two-Phase Pure RTX 5090 SM120 FP8 Compute (0 swap overhead)",
        "gate_params": solver_gate.count_parameters(),
        "nogate_params": solver_nogate.count_parameters(),
        "sharp_params": solver_sharp.count_parameters(),
        "gate_train_sec": ck_gate.get("train_sec"),
        "nogate_train_sec": ck_nogate.get("train_sec"),
        "sharp_train_sec": ck_sharp.get("perceptual_sharp_sec"),
        "offline_val_euler": ck_gate.get("init_val"),
        "offline_val_nogate": ck_nogate.get("best_val"),
        "offline_val_gate": ck_gate.get("best_val"),
        "perceptual_sharp_val_init": ck_sharp.get("perceptual_sharp_init"),
        "perceptual_sharp_val_best": ck_sharp.get("perceptual_sharp_best"),
        "summary_352p_6unseen": sum_a,
        "per_scene_352p": per_scene_a,
        "summary_480p_3unseen": sum_b,
        "per_scene_480p": per_scene_b,
    }
    EVAL_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full evaluation report -> {EVAL_JSON}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "collect", "train", "sharpen", "eval", "all"], default="all")
    ap.add_argument("--placement", choices=["dual_gpu", "5090_swap", "5090_gpu_stage"], default="5090_gpu_stage")
    ap.add_argument("--num_train", type=int, default=16)
    args = ap.parse_args()

    if args.stage in ("smoke", "all"):
        stage_smoke(args.placement)
    if args.stage in ("collect", "all"):
        stage_collect(num_train=args.num_train)
    if args.stage in ("train", "all"):
        stage_train()
    if args.stage in ("sharpen", "all"):
        stage_sharpen()
    if args.stage in ("eval", "all"):
        stage_eval()


if __name__ == "__main__":
    main()
