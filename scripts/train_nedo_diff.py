"""Unsupervised single-step training of NeDOVideoOptimizer on real Wan2.1 3D VAE latents (0 DiT calls)."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_diff.latent_energy import LatentConstraintSpec, LatentVideoProximalEnergy, hard_project_latent
from nedo_diff.video_optimizer import NeDOVideoOptimizer


def pick_best_device() -> torch.device:
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def sample_log_uniform(batch_size: int, lo: float, hi: float, device: torch.device) -> torch.Tensor:
    return torch.exp(torch.empty((batch_size,), device=device).uniform_(math.log(lo), math.log(hi)))


def sample_random_spec(z_clean: torch.Tensor, device: torch.device) -> LatentConstraintSpec:
    """Build diverse fixed-t proximal video guidance tasks on real Wan2.1 latents:
      - Random prior anchor perturbation simulating DiT z_hat_0 mismatch at arbitrary t
      - Mix of: (a) spatial box inpainting mask, (b) first+last keyframe bridging mask,
        (c) 2x latent super-resolution observation, and (d) temporal consistency penalty.
    """
    b, c, t, h, w = z_clean.shape
    noise_lvl = sample_log_uniform(b, 0.25, 1.8, device).view(b, 1, 1, 1, 1)
    z_anchor = (z_clean + torch.randn_like(z_clean) * noise_lvl).clamp(-6.0, 6.0)
    w_prior = sample_log_uniform(b, 0.2, 4.0, device)

    # Construct per-sample constraint masks (spatial box OR keyframe bridging)
    mask = torch.zeros((b, 1, t, h, w), device=device, dtype=z_clean.dtype)
    for i in range(b):
        mode = i % 3
        if mode == 0:
            # Video inpainting: everything observed EXCEPT a moving spatial box
            mask[i] = 1.0
            bh = int(torch.randint(h // 4, max(h // 2, h // 4 + 1), (1,)).item())
            bw = int(torch.randint(w // 4, max(w // 2, w // 4 + 1), (1,)).item())
            y0 = int(torch.randint(0, max(h - bh, 1), (1,)).item())
            x0 = int(torch.randint(0, max(w - bw, 1), (1,)).item())
            mask[i, :, :, y0 : y0 + bh, x0 : x0 + bw] = 0.0
        elif mode == 1:
            # First-to-last keyframe bridging: frames 0 and T-1 observed, middle frames free
            mask[i, :, 0] = 1.0
            mask[i, :, -1] = 1.0
        else:
            # Sparse temporal keyframes + spatial border observed
            mask[i, :, 0] = 1.0
            mask[i, :, :, :4, :] = 1.0
            mask[i, :, :, -4:, :] = 1.0

    # Downsampled 2x observation for latent SR task diversity
    z_2d = z_clean.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    y_down = F.avg_pool2d(z_2d, kernel_size=2, stride=2)
    y_down = y_down.reshape(b, t, c, y_down.shape[-2], y_down.shape[-1]).permute(0, 2, 1, 3, 4)

    lam_mask = sample_log_uniform(b, 0.5, 20.0, device)
    # Emphasize flow-warped temporal guidance + keyframe/mask constraints
    use_sr = (torch.rand((b,), device=device) < 0.3).float()
    lam_down = sample_log_uniform(b, 0.5, 10.0, device) * use_sr
    lam_temp = sample_log_uniform(b, 0.1, 4.0, device)
    lam_spatial = sample_log_uniform(b, 0.02, 0.5, device) * (torch.rand((b,), device=device) < 0.4).float()

    # Smooth latent-grid motion field [B, T-1, 2, H, W] on 75% of batches (up to ~20 px video motion)
    if torch.rand(1).item() < 0.75:
        coarse_fl = torch.randn((b * (t - 1), 2, 4, 4), device=device) * 2.2
        flow_lat = F.interpolate(coarse_fl, size=(h, w), mode="bilinear", align_corners=True).view(b, t - 1, 2, h, w)
    else:
        flow_lat = None

    return LatentConstraintSpec(
        z_anchor=z_anchor,
        w_prior=w_prior,
        mask=mask,
        z_obs=z_clean,
        lam_mask=lam_mask,
        y_down=y_down,
        down_factor=2,
        lam_down=lam_down,
        flow_lat=flow_lat,
        lam_temp=lam_temp,
        lam_spatial=lam_spatial,
    )


def solve_adam_baseline(
    energy_fn: LatentVideoProximalEnergy,
    spec: LatentConstraintSpec,
    num_iters: int = 50,
    lr: float = 0.15,
) -> tuple[float, float, float]:
    z = spec.z_anchor.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(num_iters):
        opt.zero_grad()
        loss = energy_fn(z, spec).sum()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    e, g = energy_fn.energy_and_grad(z, spec)
    return float(e.mean().item()), float(torch.sqrt((g * g).mean()).item()), ms


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = pick_best_device()
    print(f"Training NeDOVideoOptimizer on {torch.cuda.get_device_name(device)}")

    pack = torch.load(args.latents, map_location="cpu", weights_only=True)
    all_latents = pack["latents"].float()  # [N, 16, T', H', W']
    n_total = all_latents.shape[0]
    n_val = max(4, n_total // 8)
    train_lat = all_latents[:-n_val].to(device)
    val_lat = all_latents[-n_val:].to(device)
    print(f"Loaded Wan2.1 latents: train={tuple(train_lat.shape)}, val={tuple(val_lat.shape)}")

    model = NeDOVideoOptimizer(
        latent_channels=all_latents.shape[1],
        dims=(48, 64),
        h_his=args.h_his,
        use_grad_norm=not args.no_grad_norm,
        use_local_ema=not args.no_local_ema,
        use_scale_head=not args.no_scale_head,
        use_flow_align=not args.no_flow_align,
    ).to(device)
    print(f"NeDOVideoOptimizer parameters: {model.num_parameters():,}")

    energy_fn = LatentVideoProximalEnergy(eps_temp=1e-2)
    scale_params = list(model.scale_head.parameters())
    scale_ids = {id(p) for p in scale_params}
    main_params = [p for p in model.parameters() if id(p) not in scale_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": args.lr},
            {"params": scale_params, "lr": args.lr * 0.25},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.lr * 0.05
    )

    # Fixed validation spec + Adam(50) reference
    torch.manual_seed(1234)
    val_spec = sample_random_spec(val_lat[:4], device)
    e0_val, g0_val = energy_fn.energy_and_grad(val_spec.z_anchor, val_spec)
    e_adam, g_adam, ms_adam = solve_adam_baseline(energy_fn, val_spec, num_iters=50, lr=0.15)
    print(
        f"Val ref: G(anchor)={e0_val.mean().item():.4f} (||g||={torch.sqrt((g0_val**2).mean()).item():.3f}) | "
        f"Adam(50) G={e_adam:.4f} (||g||={g_adam:.3f}, {ms_adam:.1f} ms)"
    )
    torch.manual_seed(args.seed)

    t_start = time.perf_counter()
    for step_idx in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        freeze_scale = step_idx <= args.scale_warmup

        idx = torch.randint(0, train_lat.shape[0], (args.batch_size,), device=device)
        z_clean = train_lat[idx]
        spec = sample_random_spec(z_clean, device)

        z = spec.z_anchor.clone()
        b, _, t, h, w = z.shape
        s_prev = torch.full((b, 1, t, h, w), 0.5, device=device, dtype=z.dtype)
        g_hist: deque[torch.Tensor] = deque(maxlen=max(model.h_his, 1))
        dz_hist: deque[torch.Tensor] = deque(maxlen=max(model.h_his, 1))
        v_ema = None

        step_loss = 0.0
        for _ in range(args.num_iters):
            e_curr, g_k = energy_fn.energy_and_grad(z, spec)
            dz, s_k, _, v_k = model.step(
                g_k,
                list(g_hist),
                list(dz_hist),
                s_prev,
                v_ema=v_ema,
                flow_lat=spec.flow_lat,
                freeze_scale=freeze_scale,
            )
            e_next = energy_fn(z + dz, spec)
            loss_k = (e_next / (e_curr.detach() + 1e-4)).mean()
            (loss_k / args.num_iters).backward()
            step_loss += float(loss_k.item()) / args.num_iters

            dz_det = dz.detach()
            z = (z + dz_det).detach()
            v_ema = v_k.detach()
            if model.h_his > 0:
                g_hist.appendleft(g_k.detach())
                dz_hist.appendleft(dz_det)
            s_prev = s_k.detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step_idx % args.log_every == 0 or step_idx == 1 or step_idx == args.steps:
            model.eval()
            torch.cuda.synchronize()
            tv0 = time.perf_counter()
            tr = model.solve(
                energy_fn, val_spec, num_iters=args.num_iters, init_scale=0.5, record_trace=True, freeze_scale=freeze_scale
            )
            torch.cuda.synchronize()
            ms_nedo = (time.perf_counter() - tv0) * 1000.0
            s_str = "->".join(f"{s:.2f}" for s in tr.scales[1:])
            elapsed = time.perf_counter() - t_start
            print(
                f"Step {step_idx:4d}/{args.steps} ({elapsed:5.1f}s) | loss={step_loss:.4f} | "
                f"val G={tr.energies[-1]:.4f} (Adam50={e_adam:.4f}) | "
                f"||g||={tr.grad_rms[-1]:.3f} (Adam50={g_adam:.3f}) | "
                f"{ms_nedo:.1f} ms | s=[{s_str}]"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "latent_channels": int(all_latents.shape[1]),
                "dims": (48, 64),
                "h_his": args.h_his,
                "use_grad_norm": not args.no_grad_norm,
                "use_local_ema": not args.no_local_ema,
                "use_scale_head": not args.no_scale_head,
                "use_flow_align": not args.no_flow_align,
            },
        },
        out_path,
    )
    print(f"Saved NeDOVideoOptimizer checkpoint to {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--latents", type=str, default=str(ROOT / "data" / "wan_davis_latents.pt"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-iters", type=int, default=10)
    p.add_argument("--h-his", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--scale-warmup", type=int, default=60)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-grad-norm", action="store_true")
    p.add_argument("--no-local-ema", action="store_true")
    p.add_argument("--no-scale-head", action="store_true")
    p.add_argument("--no-flow-align", action="store_true")
    p.add_argument("--out", type=str, default=str(ROOT / "outputs" / "nedo_wan_flow_aligned_ckpt.pt"))
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
