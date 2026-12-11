#!/usr/bin/env python3
"""Phase B Step 2: Train Dedicated 1-NFE NeDO-Lightning v2.1 Solvers (3-Step & 4-Step) on RTX 4080.

Trains 4 clean, stability-fixed, aspect-invariant 1-NFE (CFG=1.0) solvers on the 48 multi-bucket
12-step Lightning UniPC trajectories (/mnt/disk2/deflow/data/wan22_a14b_lightning_trajs/):
  1. `nedo_lightning_3st_inspan.pt` (46K params, 3 learned sigmas — 25% faster, 100% grid-invariant)
  2. `nedo_lightning_3st_full.pt`   (7.52M params, 3 learned sigmas + gentle 1-round live DAgger)
  3. `nedo_lightning_4st_inspan.pt` (46K params, 4 learned sigmas — 100% grid-invariant)
  4. `nedo_lightning_4st_full.pt`   (7.52M params, 4 learned sigmas + gentle 1-round live DAgger)

All use v2.1 upgrades: scale_on_vms=True, nonneg_hf_guard=True, aspect_invariant_attn=True, NO InnerRefiner.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.wan22_a14b_fp8_engine import (
    DEFAULT_LIGHTNING_LORA_DIR,
    Wan22A14BFP8Engine,
    attach_lora_to_fp8_expert,
    load_wan22_a14b_fp8_expert,
)
from scripts.run_wan22_a14b_v2_pipeline import grad_l1_3d
from scripts.validate_wan22_vertical_and_ood_4080 import DynamicBlockOffloadManager
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload

DATA_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_lightning_trajs")
CKPT_DIR = Path("/mnt/disk2/deflow/checkpoints")
LOG_JSON = Path("/mnt/disk2/deflow/outputs/wan22_a14b_nedo_lightning_train_log.json")


def load_ltx_datasets() -> tuple[dict[str, list[dict]], list[dict]]:
    buckets: dict[str, list[dict]] = {}
    for p in sorted(DATA_DIR.glob("ltx_tr_*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        shape_key = f"{d.get('bucket', 'mb')}_{tuple(d['z_traj'].shape[2:])}"
        d["_bucket"] = shape_key
        buckets.setdefault(shape_key, []).append(d)
    val_clips = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(DATA_DIR.glob("ltx_val_*.pt"))]
    print("[LTX-Train] Loaded multi-bucket 12-step Lightning trajectories:", flush=True)
    for k, v in sorted(buckets.items()):
        print(f"  {k:34s}: {len(v):2d} clips | z={tuple(v[0]['z_traj'].shape)}", flush=True)
    print(f"  val (2 land + 2 vert)             : {len(val_clips):2d} clips", flush=True)
    return buckets, val_clips


def sample_balanced_batch(buckets: dict[str, list[dict]], rng: random.Random) -> tuple[str, list[dict]]:
    keys = list(buckets.keys())
    weights = []
    for k in keys:
        if "land_16x9_17f" in k:
            weights.append(0.32)
        elif "vert_9x16_17f" in k:
            weights.append(0.30)
        elif "33f" in k:
            weights.append(0.18)
        elif "square_1x1_17f" in k:
            weights.append(0.14)
        else:
            weights.append(0.06)
    bkey = rng.choices(keys, weights=weights, k=1)[0]
    pool = buckets[bkey]
    bs = 2 if "33f" in bkey else min(4, len(pool))
    clips = rng.sample(pool, k=bs) if len(pool) >= bs else [rng.choice(pool) for _ in range(bs)]
    return bkey, clips


def interp_teacher(s_full: torch.Tensor, x_full: torch.Tensor, s_q: torch.Tensor) -> torch.Tensor:
    """Differentiably interpolate along descending sigma grid s_full [K] for tensor x_full [B, K, ...]."""
    # s_full is descending [1.0, ..., 0.0]; negate for ascending searchsorted
    s_asc = -s_full
    q_asc = -s_q
    idx = torch.searchsorted(s_asc, q_asc).clamp(1, len(s_full) - 1)
    s_hi = s_full[idx - 1]
    s_lo = s_full[idx]
    w = ((s_hi - s_q) / (s_hi - s_lo + 1e-8)).clamp(0.0, 1.0)
    return (1.0 - w) * x_full[:, idx - 1] + w * x_full[:, idx]


def compute_ltx_offline_loss(
    model: NeDODualExpertODESolverV2,
    clips: list[dict],
    device: str,
    hflip: bool = False,
    state_noise_std: float = 0.0,
) -> tuple[torch.Tensor, float]:
    s_full = clips[0]["sigmas"].to(device=device, dtype=torch.float32)  # [13]
    z_full = torch.stack([c["z_traj"] for c in clips], dim=0).to(device=device, dtype=torch.float32)  # [B, 13, 16, T, H, W]
    v_full = torch.stack([c["v_cond"] for c in clips], dim=0).to(device=device, dtype=torch.float32)  # [B, 12, 16, T, H, W]
    if hflip:
        z_full = torch.flip(z_full, dims=[-1])
        v_full = torch.flip(v_full, dims=[-1])

    sigmas = model.sigma_sched.get_sigmas().to(device=device, dtype=torch.float32)  # [N+1]
    N = len(sigmas) - 1
    B = z_full.shape[0]
    boundary_sigma = 0.900

    z_cur = z_full[:, 0]
    hist = SolverHistoryV2()
    total_loss = torch.zeros((), device=device)

    for k in range(N):
        s_k, s_nxt = sigmas[k], sigmas[k + 1]
        # Interpolate teacher velocity at s_k (from s_full[:-1]) and teacher target state at s_nxt
        v_k = interp_teacher(s_full[:-1], v_full, s_k)
        z_tgt = interp_teacher(s_full, z_full, s_nxt)
        z_in = z_cur + state_noise_std * torch.randn_like(z_cur) if (state_noise_std > 0.0 and k > 0) else z_cur

        cur_eid = 1 if float(s_k.item()) < boundary_sigma else 0
        eid_t = torch.full((B,), float(cur_eid), device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_next, v_eff_act, sg_new, v_cfg = model.step_velocity(
                z_t=z_in, v_cond=v_k, v_uncond=v_k,
                sigma=s_k.expand(B), sigma_next=s_nxt.expand(B),
                expert_id=eid_t, guidance_scale=1.0,
                v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                scale_global_prev=hist.scale_global,
            )
        z_next = z_next.float()
        v_eff_act = v_eff_act.float()
        v_cfg = v_cfg.float()
        # Weight final step heavily (where crisp video detail lands!)
        w_step = 2.5 if k == N - 1 else 1.0
        step_mse = F.mse_loss(z_next, z_tgt)
        step_grad = grad_l1_3d(z_next, z_tgt)
        total_loss = total_loss + w_step * (step_mse + 0.12 * step_grad)

        hist.push(v_cfg.detach(), v_eff_act.detach(), float((s_k - s_nxt).clamp(min=1e-5).item()), cur_eid, sg_new.detach(), max_his=3)
        z_cur = z_next

    final_rmse = float((z_cur.detach() - z_full[:, -1]).pow(2).mean().sqrt().item())
    return total_loss / float(N), final_rmse


@torch.no_grad()
def eval_ltx_val(model: NeDODualExpertODESolverV2, val_clips: list[dict], device: str) -> dict:
    model.eval()
    rmses = []
    euler_rmses = []
    sigmas = model.sigma_sched.get_sigmas().to(device=device, dtype=torch.float32)
    N = len(sigmas) - 1
    for c in val_clips:
        s_full = c["sigmas"].to(device=device, dtype=torch.float32)
        z_full = c["z_traj"].unsqueeze(0).to(device=device, dtype=torch.float32)
        v_full = c["v_cond"].unsqueeze(0).to(device=device, dtype=torch.float32)
        z_cur = z_full[:, 0]
        z_eul = z_full[:, 0].clone()
        hist = SolverHistoryV2()
        for k in range(N):
            s_k, s_nxt = sigmas[k], sigmas[k + 1]
            v_k = interp_teacher(s_full[:-1], v_full, s_k)
            cur_eid = 1 if float(s_k.item()) < 0.900 else 0
            eid_t = torch.tensor([float(cur_eid)], device=device, dtype=torch.float32)
            z_cur, v_act, sg_new, v_cfg = model.step_velocity(
                z_t=z_cur, v_cond=v_k, v_uncond=v_k,
                sigma=s_k.view(1), sigma_next=s_nxt.view(1),
                expert_id=eid_t, guidance_scale=1.0,
                v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                scale_global_prev=hist.scale_global,
            )
            hist.push(v_cfg, v_act, float((s_k - s_nxt).clamp(min=1e-5).item()), cur_eid, sg_new, max_his=3)
            z_eul = z_eul + (s_nxt - s_k) * v_k
        rmses.append(float((z_cur - z_full[:, -1]).pow(2).mean().sqrt().item()))
        euler_rmses.append(float((z_eul - z_full[:, -1]).pow(2).mean().sqrt().item()))
    return {"val_rmse": round(float(np.mean(rmses)), 4), "euler_same_sig_rmse": round(float(np.mean(euler_rmses)), 4)}


def train_offline(tag: str, n_steps: int, inspan_only: bool, init_sigmas: list[float], buckets: dict, val_clips: list, ckpt_out: Path, train_iters: int = 1600, lr: float = 1e-3, device: str = "cuda:0") -> dict:
    print(f"\n================ OFFLINE TRAIN [{tag}] ({n_steps}st, inspan={inspan_only}, iters={train_iters}) ================", flush=True)
    t0 = time.perf_counter()
    n_hi = sum(1 for s in init_sigmas[:-1] if s >= 0.900)
    n_lo = n_steps - n_hi
    mk = dict(
        latent_channels=16,
        c0=80, c1=128, c2=192, c3=224, cond_dim=96,
        boundary_sigma=0.900,
        n_hi_sched=n_hi,
        n_lo_sched=n_lo,
        init_sigmas=init_sigmas,
        use_inner_refiner=False,
        inspan_only=inspan_only,
        scale_on_vms=True,
        nonneg_hf_guard=True,
        aspect_invariant_attn=True,
    )
    model = NeDODualExpertODESolverV2(**mk).to(device)
    pcounts = model.count_parameters()
    print(f"[{tag}] Params: {pcounts}", flush=True)

    sched_params = list(model.sigma_sched.parameters())
    sched_ids = {id(p) for p in sched_params}
    main_params = [p for p in model.parameters() if id(p) not in sched_ids]
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": lr, "weight_decay": 1e-4},
        {"params": sched_params, "lr": lr * 0.4, "weight_decay": 0.0},
    ])
    rng = random.Random(100 + n_steps + (10 if inspan_only else 0))
    best_val = 1e9
    best_sd = None
    best_meta = {}

    for it in range(1, train_iters + 1):
        model.train()
        if it <= 80:
            lrm = it / 80.0
        else:
            prog = (it - 80) / max(1, train_iters - 80)
            lrm = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr * lrm
        opt.param_groups[1]["lr"] = lr * 0.4 * lrm

        _, clips = sample_balanced_batch(buckets, rng)
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_ltx_offline_loss(
            model, clips, device=device, hflip=(rng.random() < 0.5),
            state_noise_std=(0.02 if it > 150 else 0.0),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % 200 == 0 or it == train_iters:
            vm = eval_ltx_val(model, val_clips, device)
            sigs = [round(float(x), 4) for x in model.sigma_sched.get_sigmas().detach().cpu()]
            print(f"  [{tag}] it {it:4d}/{train_iters} ({time.perf_counter()-t0:.0f}s) | val_rmse={vm['val_rmse']:.4f} (euler={vm['euler_same_sig_rmse']:.4f}) | sigs={sigs}", flush=True)
            if vm["val_rmse"] < best_val:
                best_val = vm["val_rmse"]
                best_meta = {**vm, "iter": it, "learned_sigmas": sigs}
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model_kwargs": mk, "state_dict": best_sd, "val_metrics": best_meta, "param_counts": pcounts, "is_lightning_lora": True, "num_steps": n_steps}, ckpt_out)
    dt = round(time.perf_counter() - t0, 1)
    print(f"[{tag}] SAVED {ckpt_out} (best val_rmse={best_val:.4f}) in {dt}s", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return {"elapsed_sec": dt, "best": best_meta, "param_counts": pcounts}


@torch.no_grad()
def collect_ltx_dagger_2swap(model: NeDODualExpertODESolverV2, clips: list[dict], eng: Wan22A14BFP8Engine, prompt_embs: dict, device: str = "cuda:0") -> list[dict]:
    """2-Swap Phase-Batched Live 1-NFE On-Policy DAgger Rollout (~3 min for 32 clips!)."""
    sigmas = model.sigma_sched.get_sigmas().detach().to(device=device, dtype=torch.float32)
    N = len(sigmas) - 1
    boundary_ts = 900.0
    model.eval().to(device)

    rollouts = []
    for c in clips:
        s_full = c["sigmas"].float()
        z_full = c["z_traj"].unsqueeze(0).float()
        z_tgts = [interp_teacher(s_full, z_full, sigmas[k].cpu())[0].to(torch.float16) for k in range(N + 1)]
        rollouts.append({
            "clip": c, "z_t": c["z_traj"][0:1].float(), "k": 0, "hist": SolverHistoryV2(),
            "z_on": [], "v_on": [], "eid_on": [], "z_tgts": z_tgts,
        })

    mgr = DynamicBlockOffloadManager(device)
    lora_files = {
        "high": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "high_noise_model.safetensors"),
        "low": os.path.join(DEFAULT_LIGHTNING_LORA_DIR, "low_noise_model.safetensors"),
    }
    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        expert = load_wan22_a14b_fp8_expert(path, device=device, compute_dtype=eng.compute_dtype)
        attach_lora_to_fp8_expert(expert, lora_files[phase], strength=1.0)
        torch.cuda.empty_cache()
        for r in rollouts:
            c = r["clip"]
            off = 8 if c["frames"] >= 33 else 5
            configure_expert_offload(expert, off, mgr, device)
            cond_dev = c["condition_20ch"].unsqueeze(0).to(device=device, dtype=torch.float32)
            pe_dev = prompt_embs[c["prompt"]].to(device=device, dtype=eng.compute_dtype)
            z_t = r["z_t"].to(device)
            hist: SolverHistoryV2 = r["hist"]
            hist.v_hist = [x.to(device) for x in hist.v_hist]
            hist.veff_hist = [x.to(device) for x in hist.veff_hist]
            if hist.scale_global is not None:
                hist.scale_global = hist.scale_global.to(device)

            k = r["k"]
            while k < N:
                s_k, s_nxt = sigmas[k], sigmas[k + 1]
                t_sc = float(s_k.item() * 1000.0)
                is_low = t_sc < boundary_ts
                if phase == "high" and is_low:
                    break
                cur_eid = 1 if is_low else 0
                x_in = torch.cat([z_t, cond_dev], dim=1).to(dtype=torch.bfloat16)
                vc = expert(hidden_states=x_in, timestep=torch.tensor([t_sc], device=device), encoder_hidden_states=pe_dev, return_dict=False)[0].float()
                r["z_on"].append(z_t[0].cpu().to(torch.float16))
                r["v_on"].append(vc[0].cpu().to(torch.float16))
                r["eid_on"].append(cur_eid)
                eid_t = torch.tensor([float(cur_eid)], device=device, dtype=torch.float32)
                z_next, v_act, sg_new, v_cfg = model.step_velocity(
                    z_t=z_t, v_cond=vc, v_uncond=vc, sigma=s_k.view(1), sigma_next=s_nxt.view(1),
                    expert_id=eid_t, guidance_scale=1.0,
                    v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                    h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
                )
                hist.push(v_cfg, v_act, float((s_k - s_nxt).clamp(min=1e-5).item()), cur_eid, sg_new, max_his=3)
                z_t = z_next
                k += 1

            hist.v_hist = [x.cpu() for x in hist.v_hist]
            hist.veff_hist = [x.cpu() for x in hist.veff_hist]
            if hist.scale_global is not None:
                hist.scale_global = hist.scale_global.cpu()
            r["z_t"] = z_t.cpu()
            r["k"] = k
            del cond_dev, pe_dev
            torch.cuda.empty_cache()
        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    model.to("cpu")
    return rollouts


def run_gentle_dagger(tag: str, ckpt_in: Path, ckpt_out: Path, buckets: dict, val_clips: list, eng: Wan22A14BFP8Engine, prompt_embs: dict, iters: int = 600, lr: float = 2.5e-4, device: str = "cuda:0") -> dict:
    print(f"\n================ GENTLE LIVE DAGGER [{tag}] ================", flush=True)
    t0 = time.perf_counter()
    ck = torch.load(ckpt_in, map_location="cpu", weights_only=False)
    mk = ck["model_kwargs"]
    model = NeDODualExpertODESolverV2(**mk).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    # Freeze learned sigmas during DAgger so on-policy states match exact rollout grid!
    for p in model.sigma_sched.parameters():
        p.requires_grad_(False)

    # Select balanced subset of 28 clips across all buckets for fast 2-swap rollout (~2.5 min!)
    rng = random.Random(777)
    sel = []
    for k, pool in sorted(buckets.items()):
        take = min(len(pool), 8 if "17f" in k and ("land" in k or "vert" in k) else 4)
        sel.extend(pool[:take])
    print(f"[{tag}] Rolling out live on {len(sel)} multi-bucket clips...", flush=True)
    rollouts = collect_ltx_dagger_2swap(model, sel, eng, prompt_embs, device=device)
    sigmas = model.sigma_sched.get_sigmas().detach().to(device=device, dtype=torch.float32)
    N = len(sigmas) - 1

    # Group rollouts by spatial-temporal shape for batching
    dag_buckets: dict[str, list[dict]] = {}
    for r in rollouts:
        skey = str(tuple(r["z_on"][0].shape))
        dag_buckets.setdefault(skey, []).append(r)

    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    best_val = 1e9
    best_sd = None
    best_meta = {}

    for it in range(1, iters + 1):
        model.train()
        prog = it / float(iters)
        opt.param_groups[0]["lr"] = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)

        # 60% on-policy detached 1-step Lyapunov pull + 40% clean offline teacher replay
        if rng.random() < 0.60:
            skey = rng.choice(list(dag_buckets.keys()))
            pool = dag_buckets[skey]
            r = rng.choice(pool)
            hist = SolverHistoryV2()
            loss_d = torch.zeros((), device=device)
            for k in range(N):
                s_k, s_nxt = sigmas[k], sigmas[k + 1]
                z_k = r["z_on"][k].unsqueeze(0).to(device=device, dtype=torch.float32)
                v_k = r["v_on"][k].unsqueeze(0).to(device=device, dtype=torch.float32)
                z_tgt = r["z_tgts"][k + 1].unsqueeze(0).to(device=device, dtype=torch.float32)
                cur_eid = r["eid_on"][k]
                eid_t = torch.tensor([float(cur_eid)], device=device, dtype=torch.float32)
                z_next, v_act, sg_new, v_cfg = model.step_velocity(
                    z_t=z_k, v_cond=v_k, v_uncond=v_k, sigma=s_k.view(1), sigma_next=s_nxt.view(1),
                    expert_id=eid_t, guidance_scale=1.0,
                    v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                    h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
                )
                w_step = 2.5 if k == N - 1 else 1.0
                loss_d = loss_d + w_step * (F.mse_loss(z_next, z_tgt) + 0.12 * grad_l1_3d(z_next, z_tgt))
                hist.push(v_cfg.detach(), v_act.detach(), float((s_k - s_nxt).clamp(min=1e-5).item()), cur_eid, sg_new.detach(), max_his=3)
            loss = loss_d / float(N)
        else:
            _, clips = sample_balanced_batch(buckets, rng)
            loss, _ = compute_ltx_offline_loss(model, clips, device=device, hflip=(rng.random() < 0.5))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % 200 == 0 or it == iters:
            vm = eval_ltx_val(model, val_clips, device)
            print(f"  [{tag}] it {it:3d}/{iters} ({time.perf_counter()-t0:.0f}s) | val_rmse={vm['val_rmse']:.4f}", flush=True)
            if vm["val_rmse"] < best_val:
                best_val = vm["val_rmse"]
                best_meta = {**vm, "iter": it, "learned_sigmas": [round(float(x), 4) for x in sigmas.cpu()]}
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save({"model_kwargs": mk, "state_dict": best_sd, "val_metrics": best_meta, "param_counts": ck["param_counts"], "is_lightning_lora": True, "num_steps": N}, ckpt_out)
    dt = round(time.perf_counter() - t0, 1)
    print(f"[{tag}] SAVED {ckpt_out} (best val_rmse={best_val:.4f}) in {dt}s", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return {"elapsed_sec": dt, "best": best_meta}


def main():
    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Train-NeDO-Lightning] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    buckets, val_clips = load_ltx_datasets()
    SIG_3ST = [1.0, 0.9091, 0.7143, 0.0]
    SIG_4ST = [1.0, 0.9375, 0.8333, 0.625, 0.0]

    log = {"gpu": gpu_name, "runs": {}}
    log["runs"]["ltx_3st_inspan"] = train_offline(
        "LTX-3st-InSpan", 3, True, SIG_3ST, buckets, val_clips,
        CKPT_DIR / "nedo_lightning_3st_inspan.pt", train_iters=1400, lr=1.5e-3,
    )
    log["runs"]["ltx_4st_inspan"] = train_offline(
        "LTX-4st-InSpan", 4, True, SIG_4ST, buckets, val_clips,
        CKPT_DIR / "nedo_lightning_4st_inspan.pt", train_iters=1400, lr=1.5e-3,
    )
    log["runs"]["ltx_3st_full_off"] = train_offline(
        "LTX-3st-Full-Off", 3, False, SIG_3ST, buckets, val_clips,
        CKPT_DIR / "nedo_lightning_3st_full_offline.pt", train_iters=1800, lr=1.0e-3,
    )
    log["runs"]["ltx_4st_full_off"] = train_offline(
        "LTX-4st-Full-Off", 4, False, SIG_4ST, buckets, val_clips,
        CKPT_DIR / "nedo_lightning_4st_full_offline.pt", train_iters=1800, lr=1.0e-3,
    )

    # Gentle 1-round live DAgger for both 3st-Full and 4st-Full!
    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([c["prompt"] for pool in buckets.values() for c in pool]))
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    log["runs"]["ltx_3st_full_dag"] = run_gentle_dagger(
        "LTX-3st-Full-DAgger", CKPT_DIR / "nedo_lightning_3st_full_offline.pt",
        CKPT_DIR / "nedo_lightning_3st_full_dagger.pt", buckets, val_clips, eng, prompt_embs,
    )
    log["runs"]["ltx_4st_full_dag"] = run_gentle_dagger(
        "LTX-4st-Full-DAgger", CKPT_DIR / "nedo_lightning_4st_full_offline.pt",
        CKPT_DIR / "nedo_lightning_4st_full_dagger.pt", buckets, val_clips, eng, prompt_embs,
    )

    log["total_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    LOG_JSON.write_text(json.dumps(log, indent=2))
    print(f"\n[DONE] All NeDO-Lightning checkpoints trained in {log['total_min']} min -> {LOG_JSON}", flush=True)


if __name__ == "__main__":
    main()
