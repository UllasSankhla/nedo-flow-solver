"""Unsupervised single-step training for NeDO-Flow v4 (Mini-U-Net + Spatial Trust-Region Scale)."""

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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_flow.datasets import DAVISPairDataset
from nedo_flow.energy import VariationalFlowEnergy, build_image_pyramid, upsample_flow
from nedo_flow.synthetic import generate_synthetic_batch
from nedo_flow.unet_model import NeDOUNetOptimizer


def pick_best_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def sample_log_uniform(batch_size: int, lo: float, hi: float, device: torch.device) -> torch.Tensor:
    u = torch.empty((batch_size,), device=device).uniform_(math.log(lo), math.log(hi))
    return torch.exp(u)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = pick_best_device()
    print(f"Training NeDO-Flow v4 (Mini-U-Net + Spatial Scale) on {device} ({torch.cuda.get_device_name(device)})")

    dims = (24, 32, 48)
    model = NeDOUNetOptimizer(dims=dims, h_his=args.h_his).to(device)
    print(f"Model parameters: {model.num_parameters():,}")

    ds = DAVISPairDataset(
        args.davis_dir, split="train", crop_size=args.img_size, max_stride=args.max_stride, augment=True
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
    )
    data_iter = iter(loader)
    print(f"Using REAL unlabeled DAVIS 2017 training pairs (max_stride={args.max_stride}): {len(ds):,} pairs")

    energy_fn = VariationalFlowEnergy(lam_smooth=0.08, alpha_grad=0.5)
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

    # Held-out synthetic moving-object validation batch
    torch.manual_seed(999)
    val_i0, val_i1, val_gt = generate_synthetic_batch(
        batch_size=4, h=256, w=256, max_disp=12.0, with_moving_object=True, device=device
    )
    val_pair = energy_fn.prepare_pair(val_i0, val_i1)
    print(
        f"Val reference: G(0)={energy_fn(torch.zeros_like(val_gt), val_pair, lam_smooth=0.1).mean().item():.5f} | "
        f"G(GT)={energy_fn(val_gt, val_pair, lam_smooth=0.1).mean().item():.5f}"
    )
    torch.manual_seed(args.seed)

    iter_sched = (10, 8, 6, 5, 3)
    scale_sched = (1.8, 1.5, 1.2, 0.9, 0.6)
    total_inner = sum(iter_sched)
    t_start = time.perf_counter()

    for step_idx in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        freeze_scale = step_idx <= args.scale_warmup

        try:
            img0, img1 = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            img0, img1 = next(data_iter)
        img0 = img0.to(device, non_blocking=True)
        img1 = img1.to(device, non_blocking=True)

        if step_idx <= 160:
            lam = sample_log_uniform(args.batch_size, 0.02, 0.3, device)
        else:
            lam = sample_log_uniform(args.batch_size, 0.005, 1.5, device)

        pyr0 = build_image_pyramid(img0, num_levels=5)
        pyr1 = build_image_pyramid(img1, num_levels=5)

        u = None
        step_loss_sum = 0.0

        for idx_cf, lvl in enumerate(range(4, -1, -1)):
            i0, i1 = pyr0[lvl], pyr1[lvl]
            b, _, h, w = i0.shape
            u = torch.zeros((b, 2, h, w), device=device, dtype=i0.dtype) if u is None else upsample_flow(u.detach(), (h, w))

            pair = energy_fn.prepare_pair(i0, i1)
            s_prev = torch.full((b, 1, h, w), scale_sched[idx_cf], device=device, dtype=i0.dtype)
            g_hist: deque[torch.Tensor] = deque(maxlen=max(model.h_his, 1))
            du_hist: deque[torch.Tensor] = deque(maxlen=max(model.h_his, 1))
            v_ema = None

            for _ in range(iter_sched[idx_cf]):
                e_curr, g_k = energy_fn.energy_and_grad(u, pair, lam_smooth=lam)
                delta_u, s_k, _, v_k = model.step(
                    g_k, list(g_hist), list(du_hist), s_prev, v_ema=v_ema, freeze_scale=freeze_scale
                )
                e_next = energy_fn(u + delta_u, pair, lam_smooth=lam)
                loss_k = (e_next / (e_curr.detach() + 1e-4)).mean()
                (loss_k / total_inner).backward()
                step_loss_sum += float(loss_k.item()) / total_inner

                du_det = delta_u.detach()
                u = (u + du_det).detach()
                v_ema = v_k.detach()
                if model.h_his > 0:
                    g_hist.appendleft(g_k.detach())
                    du_hist.appendleft(du_det)
                s_prev = s_k.detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step_idx % args.log_every == 0 or step_idx == 1 or step_idx == args.steps:
            model.eval()
            val_trace = model.solve_pyramid(
                energy_fn,
                val_i0,
                val_i1,
                num_levels=5,
                iters_per_level=iter_sched,
                init_scale=scale_sched,
                lam_smooth=0.1,
                record_finest_trace=True,
                freeze_scale=freeze_scale,
            )
            e_ratio = val_trace.energies[-1] / max(val_trace.energies[0], 1e-8)
            val_epe = (
                torch.linalg.norm(
                    val_trace.flow[:, :, 12:-12, 12:-12] - val_gt[:, :, 12:-12, 12:-12], dim=1
                )
                .mean()
                .item()
            )
            scales_str = "->".join(f"{s:.2f}" for s in val_trace.scales[1:])
            elapsed = time.perf_counter() - t_start
            print(
                f"Step {step_idx:4d}/{args.steps} ({elapsed:5.1f}s) | loss={step_loss_sum:.4f} | "
                f"val E={val_trace.energies[-1]:.5f} (ratio={e_ratio:.3f}) | "
                f"EPE={val_epe:.3f} px | s_mean=[{scales_str}]"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_class": "NeDOUNetOptimizer",
            "model_state": model.state_dict(),
            "config": {"dims": dims, "h_his": args.h_his},
        },
        out_path,
    )
    print(f"Saved v4 checkpoint to {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--davis-dir", type=str, default=str(ROOT / "data" / "DAVIS"))
    p.add_argument("--max-stride", type=int, default=5)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--img-size", type=int, default=320)
    p.add_argument("--h-his", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--scale-warmup", type=int, default=60)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default=str(ROOT / "outputs" / "nedo_flow_v4_ckpt.pt"))
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
