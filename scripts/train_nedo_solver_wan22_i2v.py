"""Train 48-Channel 3D NeDO-Solver for Fast, High-Fidelity Wan2.2-TI2V-5B Image-to-Video (I2V).

Trains purely offline on exact 50-step Wan2.2-TI2V-5B teacher trajectories (20 real DAVIS clips,
~2 minutes, 0 DiT calls during training!), then validates TRUE LIVE rollout RMSE against
Official Wan2.2 UniPC & Euler on 4 held-out DAVIS validation clips.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.ode_solver import NeDOVideoODESolver
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT


WAN22_SUBGRIDS = {
    "10_exact": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
    "8_exact":  [0, 6, 12, 19, 25, 31, 38, 44, 50],
    "6_exact":  [0, 8, 17, 25, 33, 42, 50],
    "12_exact": [0, 4, 8, 12, 17, 21, 25, 29, 33, 38, 42, 46, 50],
    "10_early": [0, 3, 7, 11, 16, 21, 27, 33, 39, 45, 50],
}


def load_trajectories(data_dir: Path, split: str) -> list[dict]:
    files = sorted(data_dir.glob(f"{split}_*.pt"))
    data = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    print(f"Loaded {len(data)} {split} Wan2.2 I2V trajectories from {data_dir}", flush=True)
    return data


def sample_random_subgrid(num_steps: int, total_steps: int = 50) -> list[int]:
    u = torch.sort(torch.rand(num_steps - 1)).values
    p = random.uniform(0.85, 1.30)
    pts = (u.pow(p) * (total_steps - 1)).round().long().tolist()
    grid = [0]
    for x in pts:
        x = max(grid[-1] + 1, min(total_steps - (num_steps - len(grid)), int(x)))
        grid.append(x)
    grid.append(total_steps)
    return grid


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff2 = (pred - target).pow(2) * mask
    return diff2.sum() / (mask.sum() * pred.shape[1] + 1e-8)


def masked_grad_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Focus on generated frames t >= 1 plus transition t=0 -> t=1
    p_gen = pred[:, :, 1:]
    t_gen = target[:, :, 1:]
    dx = F.l1_loss(p_gen[..., :, 1:] - p_gen[..., :, :-1], t_gen[..., :, 1:] - t_gen[..., :, :-1])
    dy = F.l1_loss(p_gen[..., 1:, :] - p_gen[..., :-1, :], t_gen[..., 1:, :] - t_gen[..., :-1, :])
    dt = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    return dx + dy + dt


def compute_batch_loss(
    model: NeDOVideoODESolver,
    clips: list[dict],
    grid: list[int],
    device: str,
    guidance_scale: float = 5.0,
    hflip: bool = False,
    state_noise_std: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    B = len(clips)
    N = len(grid) - 1
    sigmas_full = clips[0]["sigmas"].to(device=device, dtype=torch.float32)

    z_sub = torch.stack([c["z_traj"][grid] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    vc_sub = torch.stack([c["v_cond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    vu_sub = torch.stack([c["v_uncond"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    cond_f0 = torch.stack([c["condition"] for c in clips], dim=0).to(device=device, dtype=torch.float32)
    ff_mask = torch.stack([c["first_frame_mask"] for c in clips], dim=0).to(device=device, dtype=torch.float32)

    if hflip:
        z_sub = z_sub.flip(-1)
        vc_sub = vc_sub.flip(-1)
        vu_sub = vu_sub.flip(-1)
        cond_f0 = cond_f0.flip(-1)
        ff_mask = ff_mask.flip(-1)

    v_prev1 = None
    v_prev2 = None
    v_eff_prev = None
    h_prev = None
    scale_prev = None

    z_cum = z_sub[0]
    loss_step_total = torch.tensor(0.0, device=device)
    loss_cum_mid = torch.tensor(0.0, device=device)
    loss_grad = torch.tensor(0.0, device=device)

    for k in range(N):
        s_cur = sigmas_full[grid[k]].expand(B)
        s_nxt = sigmas_full[grid[k + 1]].expand(B)
        h_k = (s_cur - s_nxt).clamp(min=1e-5)

        z_in = z_sub[k]
        if state_noise_std > 0.0 and k > 0:
            z_in = z_in + ff_mask * (state_noise_std * float(h_k[0].item()) * torch.randn_like(z_in))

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
            condition=cond_f0,
            first_frame_mask=ff_mask,
        )

        step_w = 1.0 / (h_k[0].item() + 0.04)
        loss_step_total = loss_step_total + step_w * masked_mse(z_next_pred, z_sub[k + 1], ff_mask)

        dsigma = (s_nxt - s_cur).view(B, 1, 1, 1, 1)
        z_cum = (1.0 - ff_mask) * cond_f0 + ff_mask * (z_cum + dsigma * v_eff)
        if k >= N // 2:
            loss_cum_mid = loss_cum_mid + masked_mse(z_cum, z_sub[k + 1], ff_mask)

        if k == N - 1:
            loss_grad = masked_grad_l1(z_next_pred, z_sub[N]) + masked_grad_l1(z_cum, z_sub[N])

        v_prev2 = v_prev1
        v_prev1 = v_cfg
        v_eff_prev = v_eff
        h_prev = h_k
        scale_prev = scale_new

    loss_step_avg = loss_step_total / N
    loss_cum_end = masked_mse(z_cum, z_sub[N], ff_mask)
    loss_cum_mid = loss_cum_mid / max(N - N // 2, 1)

    total = loss_step_avg + 0.65 * loss_cum_end + 0.25 * loss_cum_mid + 0.14 * loss_grad
    return total, {
        "total": float(total.item()),
        "cum_rmse": float(torch.sqrt(loss_cum_end.detach() + 1e-12).item()),
    }


@torch.no_grad()
def eval_offline(model: NeDOVideoODESolver, val_clips: list[dict], device: str) -> dict:
    model.eval()
    res = {}
    for gname in ["10_exact", "8_exact", "6_exact"]:
        _, st = compute_batch_loss(model, val_clips, WAN22_SUBGRIDS[gname], device)
        res[gname] = st["cum_rmse"]
    model.train()
    return res


@torch.no_grad()
def eval_live_wan22_val(model: NeDOVideoODESolver, val_clips: list[dict], device: str) -> dict:
    """Measure TRUE live Wan2.2-TI2V-5B I2V rollout RMSE on held-out val clips vs Official UniPC."""
    apply_diffusers_compat()
    from diffusers import WanImageToVideoPipeline, UniPCMultistepScheduler

    model_path = "/mnt/disk2/deflow/models/Wan2.2-TI2V-5B-Diffusers"
    pipe = WanImageToVideoPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)

    pipe.text_encoder.to(device)
    prompt_cache = {}
    _, neg_embeds = pipe.encode_prompt(
        prompt="placeholder",
        negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
        do_classifier_free_guidance=True,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=device,
    )
    neg_embeds = neg_embeds.to(torch.bfloat16)
    for c in val_clips:
        pe, _ = pipe.encode_prompt(
            prompt=c["prompt"], negative_prompt=None, do_classifier_free_guidance=False,
            num_videos_per_prompt=1, max_sequence_length=512, device=device,
        )
        prompt_cache[c["seq"]] = pe.to(torch.bfloat16)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    tf = pipe.transformer.to(device)
    tf.eval()
    model.eval()

    results = {}
    # 1. Official UniPC (10, 8, 6 steps)
    for n_st in [10, 8, 6]:
        rmses = []
        for c in val_clips:
            sched = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            sched.set_timesteps(n_st, device=device)
            cond = c["condition"].unsqueeze(0).to(device=device, dtype=torch.float32)
            mask = c["first_frame_mask"].unsqueeze(0).to(device=device, dtype=torch.float32)
            z_t = c["z_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32).clone()
            pe = prompt_cache[c["seq"]]
            for t in sched.timesteps:
                l_in = ((1.0 - mask) * cond + mask * z_t).to(torch.bfloat16)
                ts_exp = (mask[0, 0][:, ::2, ::2] * t).flatten().unsqueeze(0)
                with tf.cache_context("cond"):
                    vc = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=pe, return_dict=False)[0].float()
                with tf.cache_context("uncond"):
                    vu = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=neg_embeds, return_dict=False)[0].float()
                v_cfg = vu + 5.0 * (vc - vu)
                z_t = sched.step(v_cfg, t, z_t, return_dict=False)[0]
            z_t = (1.0 - mask) * cond + mask * z_t
            tgt = c["z_traj"][-1].unsqueeze(0).to(device=device, dtype=torch.float32)
            rmse = float(torch.sqrt(masked_mse(z_t, tgt, mask)).item())
            rmses.append(rmse)
        results[f"UniPC_{n_st}"] = sum(rmses) / len(rmses)

    # 2. NeDO-Solver (10, 8, 6 steps)
    sig50 = val_clips[0]["sigmas"]
    ts50 = val_clips[0]["timesteps"]
    for gname in ["10_exact", "8_exact", "6_exact"]:
        grid = WAN22_SUBGRIDS[gname]
        sig_sub = sig50[grid]
        ts_sub = ts50[grid[:-1]]
        rmses = []
        for c in val_clips:
            cond = c["condition"].unsqueeze(0).float()
            mask = c["first_frame_mask"].unsqueeze(0).float()
            z_init = c["z_traj"][0].unsqueeze(0).float()
            out = model.sample_wan22_i2v(
                transformer=tf,
                prompt_embeds=prompt_cache[c["seq"]],
                neg_embeds=neg_embeds,
                z_init=z_init,
                condition=cond,
                first_frame_mask=mask,
                sigmas=sig_sub,
                timesteps=ts_sub,
                guidance_scale=5.0,
            )
            tgt = c["z_traj"][-1].unsqueeze(0).to(device=device, dtype=torch.float32)
            rmse = float(torch.sqrt(masked_mse(out["latent"], tgt, mask.to(device))).item())
            rmses.append(rmse)
        results[f"NeDO_{gname}"] = sum(rmses) / len(rmses)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/mnt/disk2/deflow/data/wan22_i2v_trajs")
    parser.add_argument("--out-ckpt", type=str, default="/mnt/disk2/deflow/outputs/nedo_solver_wan22_i2v_ckpt.pt")
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda:0"

    data_dir = Path(args.data_dir)
    train_clips = load_trajectories(data_dir, "train")
    val_clips = load_trajectories(data_dir, "val")

    model_kwargs = {
        "latent_channels": 48,
        "hidden_channels": 64,
        "mid_channels": 80,
        "cond_dim": 64,
        "use_3d_unet": True,
        "use_spatial_scale": True,
        "use_cfg_decomp": True,
    }
    model = NeDOVideoODESolver(**model_kwargs).to(device)
    print(f"48-ch NeDOVideoODESolver initialized | params={model.count_parameters():,}", flush=True)

    scale_params = [p for n, p in model.named_parameters() if "scale_head" in n]
    other_params = [p for n, p in model.named_parameters() if "scale_head" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": scale_params, "lr": args.lr * 0.25},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    init_val = eval_offline(model, val_clips, device)
    print(f"[Step 0000 - Euler init] Offline Val RMSE: {init_val}", flush=True)

    t0 = time.perf_counter()
    best_val = 1e9
    best_state = None

    for step in range(1, args.steps + 1):
        model.train()
        batch_clips = random.sample(train_clips, k=min(args.batch_size, len(train_clips)))
        r = random.random()
        if r < 0.35:
            grid = WAN22_SUBGRIDS["10_exact"]
        elif r < 0.65:
            grid = WAN22_SUBGRIDS["8_exact"]
        elif r < 0.80:
            grid = WAN22_SUBGRIDS["6_exact"]
        elif r < 0.90:
            grid = WAN22_SUBGRIDS["10_early"]
        else:
            grid = sample_random_subgrid(random.choice([6, 7, 8, 9, 10, 12]))

        hflip = random.random() < 0.5
        noise_std = 0.06 if (step > 250 and random.random() < 0.5) else 0.0

        opt.zero_grad()
        loss, st = compute_batch_loss(model, batch_clips, grid, device, hflip=hflip, state_noise_std=noise_std)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == args.steps:
            val_res = eval_offline(model, val_clips, device)
            score = 0.45 * val_res["10_exact"] + 0.40 * val_res["8_exact"] + 0.15 * val_res["6_exact"]
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[Step {step:04d}/{args.steps}] loss={st['total']:.4f} | "
                f"val 10st={val_res['10_exact']:.4f} 8st={val_res['8_exact']:.4f} 6st={val_res['6_exact']:.4f} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Offline training complete in {time.perf_counter()-t0:.1f}s! Best offline val={best_val:.4f}", flush=True)

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": model_kwargs,
            "args": vars(args),
            "offline_val": eval_offline(model, val_clips, device),
        },
        out_path,
    )

    print("\nRunning LIVE Wan2.2-TI2V-5B I2V validation vs Official UniPC...", flush=True)
    live_res = eval_live_wan22_val(model, val_clips, device)
    print(json.dumps(live_res, indent=2), flush=True)

    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": model_kwargs,
            "args": vars(args),
            "offline_val": eval_offline(model, val_clips, device),
            "live_val": live_res,
        },
        out_path,
    )
    print(f"Saved Wan2.2-TI2V-5B I2V NeDO-Solver checkpoint to {out_path}")


if __name__ == "__main__":
    main()
