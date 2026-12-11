"""Train 3D Spatio-Temporal NeDO-Solver for Fast, High-Fidelity Wan2.1 Video Generation.

Two-stage training:
  Stage A (Offline Multi-Grid Teacher Matching, ~60s, 0 DiT calls):
    Trains NeDOVideoODESolver on exact 50-step Wan2.1 teacher trajectories across multiple
    coarse schedules (10_shift5, 8_shift5, 10_shift3, 6_shift5, random monotone grids) with
    per-step jump loss, cumulative endpoint loss, and spatial/temporal gradient detail loss.
  Stage B (2-Round On-Policy DAgger Rollout Self-Correction, ~2.5 min):
    Rolls out NeDO-Solver live with the frozen Wan2.1 DiT on training prompts, collects real
    on-policy (z_stu, v_cond_stu, v_uncond_stu) pairs, and fine-tunes NeDO-Solver to pull
    live trajectories directly onto the 50-step teacher manifold. Evaluates TRUE LIVE rollout
    Latent RMSE against Official UniPC & Euler on held-out validation prompts!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.ode_solver import NeDOVideoODESolver, TEACHER_SUBGRIDS
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT


def load_trajectories(data_dir: Path, split: str) -> list[dict]:
    files = sorted(data_dir.glob(f"{split}_*.pt"))
    data = []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        data.append(d)
    print(f"Loaded {len(data)} {split} trajectories from {data_dir}")
    return data


def sample_random_subgrid(num_steps: int, total_steps: int = 50) -> list[int]:
    """Sample a valid monotone coarse grid 0 = i_0 < i_1 < ... < i_N = total_steps."""
    # Bias slightly toward denser high-sigma steps (early indices)
    u = torch.sort(torch.rand(num_steps - 1)).values
    # Mild power warp matching flow_shift 3..6
    p = random.uniform(0.85, 1.35)
    pts = (u.pow(p) * (total_steps - 1)).round().long().tolist()
    grid = [0]
    for x in pts:
        x = max(grid[-1] + 1, min(total_steps - (num_steps - len(grid)), int(x)))
        grid.append(x)
    grid.append(total_steps)
    return grid


def grad_detail_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Spatial (H, W) and temporal (T) finite-difference L1 loss to preserve sharp edges & motion."""
    dx_p = pred[..., :, 1:] - pred[..., :, :-1]
    dx_t = target[..., :, 1:] - target[..., :, :-1]
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    dt_p = pred[:, :, 1:] - pred[:, :, :-1]
    dt_t = target[:, :, 1:] - target[:, :, :-1]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t) + F.l1_loss(dt_p, dt_t)


def compute_offline_batch_loss(
    model: NeDOVideoODESolver,
    clips: list[dict],
    grid: list[int],
    device: str,
    guidance_scale: float = 5.0,
    hflip: bool = False,
    state_noise_std: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Unroll NeDO-Solver along a coarse subgrid of teacher trajectories."""
    B = len(clips)
    N = len(grid) - 1
    sigmas_full = clips[0]["sigmas"].to(device=device, dtype=torch.float32)

    z_sub = torch.stack([c["z_traj"][grid] for c in clips], dim=1).to(device=device, dtype=torch.float32)       # [N+1, B, C, T, H, W]
    vc_sub = torch.stack([c["v_cond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32) # [N, B, C, T, H, W]
    vu_sub = torch.stack([c["v_uncond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)

    if hflip:
        z_sub = z_sub.flip(-1)
        vc_sub = vc_sub.flip(-1)
        vu_sub = vu_sub.flip(-1)

    v_prev1 = None
    v_prev2 = None
    v_eff_prev = None
    h_prev = None
    scale_prev = None

    z_cum = z_sub[0]
    loss_step_total = torch.tensor(0.0, device=device)
    loss_grad_total = torch.tensor(0.0, device=device)
    loss_cum_mid = torch.tensor(0.0, device=device)

    for k in range(N):
        s_cur = sigmas_full[grid[k]].expand(B)
        s_nxt = sigmas_full[grid[k + 1]].expand(B)
        h_k = (s_cur - s_nxt).clamp(min=1e-5)

        z_in = z_sub[k]
        if state_noise_std > 0.0 and k > 0:
            z_in = z_in + state_noise_std * float(h_k[0].item()) * torch.randn_like(z_in)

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
        )

        # 1. Exact single-step jump loss (normalized by step size so early small-h steps stay accurate!)
        step_w = 1.0 / (h_k[0].item() + 0.04)
        loss_step_total = loss_step_total + step_w * F.mse_loss(z_next_pred, z_sub[k + 1])

        # 2. Cumulative rollout consistency (using exact teacher initial state + sum of NeDO increments)
        dsigma = (s_nxt - s_cur).view(B, 1, 1, 1, 1)
        z_cum = z_cum + dsigma * v_eff
        if k >= N // 2:
            loss_cum_mid = loss_cum_mid + F.mse_loss(z_cum, z_sub[k + 1])

        if k == N - 1:
            loss_grad_total = grad_detail_loss(z_next_pred, z_sub[N]) + grad_detail_loss(z_cum, z_sub[N])

        v_prev2 = v_prev1
        v_prev1 = v_cfg
        v_eff_prev = v_eff
        h_prev = h_k
        scale_prev = scale_new

    loss_step_avg = loss_step_total / N
    loss_cum_end = F.mse_loss(z_cum, z_sub[N])
    loss_cum_mid = loss_cum_mid / max(N - N // 2, 1)

    total = loss_step_avg + 0.6 * loss_cum_end + 0.25 * loss_cum_mid + 0.12 * loss_grad_total
    stats = {
        "total": float(total.item()),
        "step_mse": float(loss_step_avg.item()),
        "cum_rmse": float(torch.sqrt(loss_cum_end.detach() + 1e-12).item()),
    }
    return total, stats


def compute_dagger_batch_loss(
    model: NeDOVideoODESolver,
    dagger_items: list[dict],
    device: str,
    guidance_scale: float = 5.0,
    hflip: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Train NeDO-Solver on REAL on-policy student rollout states paired with 50-step teacher targets."""
    # Group items must share same grid length (caller batches from same grid key)
    B = len(dagger_items)
    grid = dagger_items[0]["grid"]
    N = len(grid) - 1
    sigmas_sub = dagger_items[0]["sigmas_sub"].to(device=device, dtype=torch.float32)

    z_stu = torch.stack([d["z_stu"] for d in dagger_items], dim=1).to(device=device, dtype=torch.float32)       # [N+1, B, ...]
    vc_stu = torch.stack([d["vc_stu"] for d in dagger_items], dim=1).to(device=device, dtype=torch.float32)     # [N, B, ...]
    vu_stu = torch.stack([d["vu_stu"] for d in dagger_items], dim=1).to(device=device, dtype=torch.float32)
    z_tgt = torch.stack([d["z_tgt"] for d in dagger_items], dim=1).to(device=device, dtype=torch.float32)       # [N+1, B, ...]

    if hflip:
        z_stu = z_stu.flip(-1)
        vc_stu = vc_stu.flip(-1)
        vu_stu = vu_stu.flip(-1)
        z_tgt = z_tgt.flip(-1)

    v_prev1 = None
    v_prev2 = None
    v_eff_prev = None
    h_prev = None
    scale_prev = None

    loss_step = torch.tensor(0.0, device=device)
    loss_grad = torch.tensor(0.0, device=device)
    z_cum = z_stu[0]

    for k in range(N):
        s_cur = sigmas_sub[k].expand(B)
        s_nxt = sigmas_sub[k + 1].expand(B)
        h_k = (s_cur - s_nxt).clamp(min=1e-5)

        vc = vc_stu[k]
        vu = vu_stu[k]
        v_cfg = vu + guidance_scale * (vc - vu)

        # Feed actual on-policy student state z_stu[k] and supervise it directly onto teacher z_tgt[k+1]!
        z_next_pred, v_eff, scale_new = model.step_velocity(
            z_t=z_stu[k],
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
        )

        # Higher weight on later steps & final clean latent
        prog = (k + 1) / N
        w_k = (0.5 + 1.5 * prog) / (h_k[0].item() + 0.05)
        loss_step = loss_step + w_k * F.mse_loss(z_next_pred, z_tgt[k + 1])

        dsigma = (s_nxt - s_cur).view(B, 1, 1, 1, 1)
        z_cum = z_cum + dsigma * v_eff

        if k == N - 1:
            loss_grad = grad_detail_loss(z_next_pred, z_tgt[N]) + 0.5 * grad_detail_loss(z_cum, z_tgt[N])

        v_prev2 = v_prev1
        v_prev1 = v_cfg
        v_eff_prev = v_eff
        h_prev = h_k
        scale_prev = scale_new

    loss_step = loss_step / N
    loss_final = F.mse_loss(z_cum, z_tgt[N])
    total = loss_step + 0.8 * loss_final + 0.15 * loss_grad
    return total, {
        "total": float(total.item()),
        "cum_rmse": float(torch.sqrt(loss_final.detach() + 1e-12).item()),
    }


@torch.no_grad()
def eval_offline(model: NeDOVideoODESolver, val_clips: list[dict], device: str) -> dict:
    model.eval()
    res = {}
    for gname in ["10_shift5", "8_shift5", "10_shift3"]:
        grid = TEACHER_SUBGRIDS[gname]
        _, st = compute_offline_batch_loss(model, val_clips, grid, device, hflip=False, state_noise_std=0.0)
        res[gname] = st["cum_rmse"]
    model.train()
    return res


@torch.no_grad()
def collect_dagger_rollouts(
    model: NeDOVideoODESolver,
    pipe,
    clips: list[dict],
    prompt_embed_cache: dict[str, torch.Tensor],
    neg_embeds: torch.Tensor,
    grid_names: list[str],
    device: str,
    guidance_scale: float = 5.0,
) -> dict[str, list[dict]]:
    """Run live frozen Wan2.1 rollouts with current NeDO-Solver to collect on-policy DAgger pairs."""
    model.eval()
    collected: dict[str, list[dict]] = {g: [] for g in grid_names}

    for gname in grid_names:
        grid = TEACHER_SUBGRIDS[gname]
        sigmas_full = clips[0]["sigmas"]
        sigmas_sub = sigmas_full[grid]
        rmses = []
        for c in clips:
            z_init = c["z_traj"][0].unsqueeze(0).float()
            out = model.sample_wan(
                pipe=pipe,
                prompt=c["prompt"],
                negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
                sigmas=sigmas_sub,
                height=320,
                width=512,
                num_frames=17,
                guidance_scale=guidance_scale,
                seed=c["seed"],
                prompt_embeds=prompt_embed_cache[c["prompt"]],
                neg_embeds=neg_embeds,
                z_init=z_init,
                record_trajectory=True,
            )
            z_tgt = c["z_traj"][grid]
            rmse = float(torch.sqrt(F.mse_loss(out["latent"][0].cpu().float(), z_tgt[-1].float())).item())
            rmses.append(rmse)
            collected[gname].append({
                "grid": grid,
                "sigmas_sub": sigmas_sub,
                "z_stu": out["z_traj"],
                "vc_stu": out["v_cond"],
                "vu_stu": out["v_uncond"],
                "z_tgt": z_tgt,
            })
        print(f"  DAgger rollout [{gname:10s}] across {len(clips)} clips | mean LIVE latent RMSE = {sum(rmses)/len(rmses):.4f}", flush=True)
    model.train()
    return collected


@torch.no_grad()
def eval_live_val(
    model: NeDOVideoODESolver,
    pipe,
    val_clips: list[dict],
    prompt_embed_cache: dict[str, torch.Tensor],
    neg_embeds: torch.Tensor,
    device: str,
    guidance_scale: float = 5.0,
) -> dict[str, float]:
    """Measure TRUE live Wan2.1 rollout latent RMSE on held-out val prompts."""
    model.eval()
    results = {}
    for gname in ["10_shift5", "8_shift5", "10_shift3"]:
        grid = TEACHER_SUBGRIDS[gname]
        sigmas_sub = val_clips[0]["sigmas"][grid]
        rmses = []
        for c in val_clips:
            out = model.sample_wan(
                pipe=pipe,
                prompt=c["prompt"],
                negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
                sigmas=sigmas_sub,
                height=320,
                width=512,
                num_frames=17,
                guidance_scale=guidance_scale,
                seed=c["seed"],
                prompt_embeds=prompt_embed_cache[c["prompt"]],
                neg_embeds=neg_embeds,
                z_init=c["z_traj"][0].unsqueeze(0).float(),
                record_trajectory=False,
            )
            rmse = float(torch.sqrt(F.mse_loss(out["latent"][0].cpu().float(), c["z_traj"][-1].float())).item())
            rmses.append(rmse)
        results[gname] = sum(rmses) / len(rmses)
    model.train()
    return results


@torch.no_grad()
def eval_classical_baselines_val(
    pipe,
    val_clips: list[dict],
    prompt_embed_cache: dict[str, torch.Tensor],
    neg_embeds: torch.Tensor,
    device: str,
    guidance_scale: float = 5.0,
) -> dict[str, float]:
    """Measure Official UniPC & Euler latent RMSE on the EXACT same held-out val prompts & initial noises."""
    apply_diffusers_compat()
    from diffusers import UniPCMultistepScheduler

    tf_dtype = pipe.transformer.dtype
    res = {}

    # 1. Official UniPC (10st shift=3, 10st shift=5, 8st shift=5)
    for label, n_st, shift in [
        ("UniPC_10_shift3", 10, 3.0),
        ("UniPC_10_shift5", 10, 5.0),
        ("UniPC_8_shift5", 8, 5.0),
    ]:
        rmses = []
        for c in val_clips:
            cfg = dict(pipe.scheduler.config)
            cfg["flow_shift"] = shift
            sched = UniPCMultistepScheduler.from_config(cfg)
            sched.set_timesteps(n_st, device=device)
            z_t = c["z_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32)
            pe = prompt_embed_cache[c["prompt"]]
            for t in sched.timesteps:
                t_b = t.expand(1)
                z_in = z_t.to(tf_dtype)
                vc = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=neg_embeds, return_dict=False)[0].float()
                v_cfg = vu + guidance_scale * (vc - vu)
                z_t = sched.step(v_cfg, t, z_t, return_dict=False)[0]
            rmse = float(torch.sqrt(F.mse_loss(z_t[0].cpu().float(), c["z_traj"][-1].float())).item())
            rmses.append(rmse)
        res[label] = sum(rmses) / len(rmses)

    # 2. Pure Euler on exact teacher subgrids (10_shift5, 8_shift5)
    for label, gname in [("Euler_10_shift5", "10_shift5"), ("Euler_8_shift5", "8_shift5")]:
        grid = TEACHER_SUBGRIDS[gname]
        sigmas_sub = val_clips[0]["sigmas"][grid].to(device=device, dtype=torch.float32)
        rmses = []
        for c in val_clips:
            z_t = c["z_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32)
            pe = prompt_embed_cache[c["prompt"]]
            for k in range(len(grid) - 1):
                s0, s1 = sigmas_sub[k], sigmas_sub[k + 1]
                t_b = torch.floor(s0 * 1000.0).clamp(0, 999).long().expand(1)
                z_in = z_t.to(tf_dtype)
                vc = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=pe, return_dict=False)[0].float()
                vu = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=neg_embeds, return_dict=False)[0].float()
                v_cfg = vu + guidance_scale * (vc - vu)
                z_t = z_t + (s1 - s0) * v_cfg
            rmse = float(torch.sqrt(F.mse_loss(z_t[0].cpu().float(), c["z_traj"][-1].float())).item())
            rmses.append(rmse)
        res[label] = sum(rmses) / len(rmses)

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/mnt/disk2/deflow/data/wan_trajs")
    parser.add_argument("--out-ckpt", type=str, default="/mnt/disk2/deflow/outputs/nedo_solver_wan_ckpt.pt")
    parser.add_argument("--stage-a-steps", type=int, default=1200)
    parser.add_argument("--dagger-rounds", type=int, default=2)
    parser.add_argument("--dagger-steps", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--use-3d-unet", action="store_true", default=True)
    parser.add_argument("--no-3d-unet", dest="use_3d_unet", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda:0"

    data_dir = Path(args.data_dir)
    train_clips = load_trajectories(data_dir, "train")
    val_clips = load_trajectories(data_dir, "val")

    model = NeDOVideoODESolver(
        latent_channels=16,
        hidden_channels=40,
        mid_channels=56,
        cond_dim=48,
        use_3d_unet=args.use_3d_unet,
        use_spatial_scale=True,
        use_cfg_decomp=True,
    ).to(device)
    print(f"NeDOVideoODESolver initialized | params={model.count_parameters():,} | use_3d_unet={args.use_3d_unet}", flush=True)

    # Separate gentler LR for spatial scale_head (NeDO lesson: avoids scale collapse!)
    scale_params = [p for n, p in model.named_parameters() if "scale_head" in n]
    other_params = [p for n, p in model.named_parameters() if "scale_head" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": scale_params, "lr": args.lr * 0.25},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.stage_a_steps, eta_min=args.lr * 0.05)

    # Zero-init Euler baseline offline eval
    init_val = eval_offline(model, val_clips, device)
    print(f"[Step 0000 - Euler init] Offline Val RMSE: {init_val}", flush=True)

    # ======================== STAGE A: OFFLINE MULTI-GRID ========================
    t_a0 = time.perf_counter()
    best_val = 1e9
    best_state = None

    for step in range(1, args.stage_a_steps + 1):
        model.train()
        batch_clips = random.sample(train_clips, k=min(args.batch_size, len(train_clips)))
        r = random.random()
        if r < 0.35:
            grid = TEACHER_SUBGRIDS["10_shift5"]
        elif r < 0.60:
            grid = TEACHER_SUBGRIDS["8_shift5"]
        elif r < 0.75:
            grid = TEACHER_SUBGRIDS["10_shift3"]
        elif r < 0.85:
            grid = TEACHER_SUBGRIDS["6_shift5"]
        else:
            grid = sample_random_subgrid(random.choice([7, 8, 9, 10, 12]))

        hflip = random.random() < 0.5
        noise_std = 0.08 if (step > 200 and random.random() < 0.5) else 0.0

        opt.zero_grad()
        loss, st = compute_offline_batch_loss(model, batch_clips, grid, device, hflip=hflip, state_noise_std=noise_std)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == args.stage_a_steps:
            val_res = eval_offline(model, val_clips, device)
            score = 0.5 * val_res["10_shift5"] + 0.5 * val_res["8_shift5"]
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[Stage A {step:04d}/{args.stage_a_steps}] loss={st['total']:.4f} | "
                f"val 10_s5={val_res['10_shift5']:.4f} 8_s5={val_res['8_shift5']:.4f} 10_s3={val_res['10_shift3']:.4f} "
                f"({time.perf_counter()-t_a0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Stage A complete in {time.perf_counter()-t_a0:.1f}s! Best offline val score={best_val:.4f}", flush=True)

    # Save Stage A checkpoint before DAgger
    stage_a_path = Path(args.out_ckpt).with_name(Path(args.out_ckpt).stem + "_stageA.pt")
    torch.save({"model": model.state_dict(), "args": vars(args), "stage": "A"}, stage_a_path)

    # ======================== STAGE B: ON-POLICY DAGGER ========================
    if args.dagger_rounds > 0:
        print("\nLoading frozen Wan2.1-T2V-1.3B for Stage B On-Policy DAgger...", flush=True)
        apply_diffusers_compat()
        from diffusers import WanPipeline

        pipe = WanPipeline.from_pretrained(
            "/mnt/disk2/deflow/models/Wan2.1-T2V-1.3B-Diffusers",
            torch_dtype=torch.bfloat16,
        ).to(device)
        pipe.transformer.eval()
        pipe.vae.eval()
        pipe.text_encoder.eval()

        # Pre-encode all train + val prompts once (~2s)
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

            prompt_cache = {}
            for c in train_clips + val_clips:
                pe, _ = pipe.encode_prompt(
                    prompt=c["prompt"],
                    negative_prompt=None,
                    do_classifier_free_guidance=False,
                    num_videos_per_prompt=1,
                    max_sequence_length=256,
                    device=device,
                )
                prompt_cache[c["prompt"]] = pe.to(torch.bfloat16)

        # Measure classical baselines on held-out val prompts (EXACT apples-to-apples!)
        print("\nEvaluating classical baselines on held-out VAL prompts...", flush=True)
        base_val = eval_classical_baselines_val(pipe, val_clips, prompt_cache, neg_embeds, device)
        for k, v in base_val.items():
            print(f"  Baseline {k:18s} | LIVE val latent RMSE = {v:.4f}", flush=True)

        # Measure Stage A live rollout BEFORE DAgger
        live_a = eval_live_val(model, pipe, val_clips, prompt_cache, neg_embeds, device)
        print(f"  NeDO-Solver (Stage A)  | LIVE val latent RMSE = {live_a}", flush=True)

        best_live = 0.5 * live_a["10_shift5"] + 0.5 * live_a["8_shift5"]
        best_live_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Persistent DAgger replay buffer across rounds (classic DAgger aggregation!)
        dagger_grids = ["10_shift5", "8_shift5", "10_shift3"]
        replay_buf: dict[str, list[dict]] = {g: [] for g in dagger_grids}

        for r_idx in range(1, args.dagger_rounds + 1):
            print(f"\n--- DAgger Round {r_idx}/{args.dagger_rounds}: Collecting on-policy student rollouts ---", flush=True)
            t_r0 = time.perf_counter()
            new_rollouts = collect_dagger_rollouts(
                model, pipe, train_clips, prompt_cache, neg_embeds, dagger_grids, device
            )
            for g in dagger_grids:
                replay_buf[g].extend(new_rollouts[g])
                # Keep at most 2 rounds per grid so recent policy stays dominant
                if len(replay_buf[g]) > len(train_clips) * 2:
                    replay_buf[g] = replay_buf[g][-len(train_clips) * 2 :]

            # Fine-tune on 65% DAgger on-policy + 35% offline teacher trajectories
            lr_dag = args.lr * (0.35 if r_idx == 1 else 0.18)
            opt_d = torch.optim.AdamW(
                [
                    {"params": other_params, "lr": lr_dag},
                    {"params": scale_params, "lr": lr_dag * 0.25},
                ],
                weight_decay=1e-4,
            )
            sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.dagger_steps, eta_min=lr_dag * 0.1)

            for step in range(1, args.dagger_steps + 1):
                model.train()
                opt_d.zero_grad()
                hflip = random.random() < 0.5
                if random.random() < 0.65:
                    gname = random.choices(dagger_grids, weights=[0.42, 0.38, 0.20], k=1)[0]
                    pool = replay_buf[gname]
                    items = random.sample(pool, k=min(args.batch_size, len(pool)))
                    loss, st = compute_dagger_batch_loss(model, items, device, hflip=hflip)
                else:
                    batch_clips = random.sample(train_clips, k=min(args.batch_size, len(train_clips)))
                    gname = random.choice(["10_shift5", "8_shift5", "10_shift3", "6_shift5"])
                    loss, st = compute_offline_batch_loss(
                        model, batch_clips, TEACHER_SUBGRIDS[gname], device, hflip=hflip, state_noise_std=0.05
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_d.step()
                sched_d.step()

                if step % 150 == 0 or step == args.dagger_steps:
                    print(f"  [DAgger R{r_idx} {step:03d}/{args.dagger_steps}] loss={st['total']:.4f} cum_rmse={st['cum_rmse']:.4f}", flush=True)

            live_r = eval_live_val(model, pipe, val_clips, prompt_cache, neg_embeds, device)
            score_r = 0.5 * live_r["10_shift5"] + 0.5 * live_r["8_shift5"]
            print(
                f"  >>> DAgger Round {r_idx} LIVE val RMSE: "
                f"10_s5={live_r['10_shift5']:.4f} | 8_s5={live_r['8_shift5']:.4f} | 10_s3={live_r['10_shift3']:.4f} "
                f"(elapsed={time.perf_counter()-t_r0:.1f}s)",
                flush=True,
            )
            if score_r < best_live:
                best_live = score_r
                best_live_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_live_state)
        final_metrics = {
            "baselines_val": base_val,
            "stage_a_val": live_a,
            "best_live_val_score": best_live,
            "final_live_val": eval_live_val(model, pipe, val_clips, prompt_cache, neg_embeds, device),
        }
    else:
        final_metrics = {"offline_val": eval_offline(model, val_clips, device)}

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": {
                "latent_channels": 16,
                "hidden_channels": 40,
                "mid_channels": 56,
                "cond_dim": 48,
                "use_3d_unet": args.use_3d_unet,
                "use_spatial_scale": True,
                "use_cfg_decomp": True,
            },
            "args": vars(args),
            "metrics": final_metrics,
        },
        out_path,
    )
    print(f"\nSaved best NeDO-Solver checkpoint to {out_path}")
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
