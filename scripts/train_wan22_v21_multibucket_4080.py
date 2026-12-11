#!/usr/bin/env python3
"""Step 6: Multi-Bucket Training + 2-Swap Live On-Policy DAgger for Wan2.2-A14B NeDO-Solver v2.1 on RTX 4080.

Trains TWO cleanly-paired models on the exact same 74 multi-bucket trajectories
(48 landscape 640x352 17f + 16 vertical 352x640 17f + 4 square 480x480 17f + 4 vertical 352x640 33f + 2 synthetic):
  1. `v2.1-InSpan` (45,992 params: Part 1 per-channel 3rd-order multistep + 1-bit MoE gate + learned sigmas):
     100% mathematically invariant to aspect ratio (16:9, 9:16, 1:1) and clip length (17f..161f)!
  2. `v2.1-Full` (7,516,684 params: scale_on_vms=True + nonneg_hf_guard=True + aspect_invariant_attn=True):
     All 3 architectural fixes + balanced multi-bucket offline training + 2-round multi-bucket live DAgger!

Supports `--stage inspan`, `--stage full_offline`, `--stage full_dagger`, or `--stage all`.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine, load_wan22_a14b_fp8_expert
from scripts.run_wan22_a14b_v2_pipeline import (
    A14B_SUBGRIDS,
    compute_v2_teacher_batch_loss,
    evaluate_v2_offline_val,
    grad_l1_3d,
    sample_random_subgrid_a14b,
)
from scripts.validate_wan22_vertical_and_ood_4080 import DynamicBlockOffloadManager
from scripts.validate_wan22_vertical_and_ood_4080_fast import configure_expert_offload, run_cfg

LAND_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_fp8_trajs")
MB_DIR = Path("/mnt/disk2/deflow/data/wan22_a14b_v21_multibucket_trajs")
CKPT_DIR = Path("/mnt/disk2/deflow/checkpoints")
CKPT_INSPAN = CKPT_DIR / "nedo_solver_v21_wan22_inspan.pt"
CKPT_FULL_OFF = CKPT_DIR / "nedo_solver_v21_wan22_full_offline.pt"
CKPT_FULL_DAG = CKPT_DIR / "nedo_solver_v21_wan22_full_dagger.pt"
LOG_JSON = Path("/mnt/disk2/deflow/outputs/wan22_a14b_v21_train_log.json")


def load_multibucket_datasets() -> tuple[dict[str, list[dict]], list[dict]]:
    """Load existing 48 landscape + 26 multi-bucket train clips grouped by (T,H,W) bucket, plus 4 val clips."""
    buckets: dict[str, list[dict]] = {}
    for p in sorted(LAND_DIR.glob("train_*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        d["_path"] = str(p)
        d["_bucket"] = "land_16x9_17f"
        buckets.setdefault("land_16x9_17f", []).append(d)

    for p in sorted(MB_DIR.glob("mb_*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        d["_path"] = str(p)
        # Group by exact spatial-temporal shape so batches stack cleanly!
        shape_key = f"{d.get('bucket', 'mb')}_{tuple(d['z_traj'].shape[2:])}"
        d["_bucket"] = shape_key
        buckets.setdefault(shape_key, []).append(d)

    val_clips = []
    for p in sorted(LAND_DIR.glob("val_*.pt")):
        val_clips.append(torch.load(p, map_location="cpu", weights_only=False))

    print("[v2.1-Data] Loaded multi-bucket datasets:", flush=True)
    for k, v in sorted(buckets.items()):
        print(f"  {k:34s}: {len(v):2d} clips | z shape {tuple(v[0]['z_traj'].shape)}", flush=True)
    print(f"  val (landscape 16:9 17f)          : {len(val_clips):2d} clips", flush=True)
    return buckets, val_clips


def sample_balanced_batch(buckets: dict[str, list[dict]], rng: random.Random) -> tuple[str, list[dict]]:
    """Sample a bucket with balanced aspect-ratio/length weighting so vertical/square/33f aren't drowned out!"""
    keys = list(buckets.keys())
    weights = []
    for k in keys:
        if "land_16x9_17f" in k:
            weights.append(0.38)
        elif "vert_9x16_17f" in k:
            weights.append(0.32)
        elif "vert_9x16_33f" in k:
            weights.append(0.14)
        elif "square_1x1_17f" in k:
            weights.append(0.10)
        else:
            weights.append(0.03)
    bkey = rng.choices(keys, weights=weights, k=1)[0]
    pool = buckets[bkey]
    # Keep batch_size=2 for 33f (memory-friendly on 4080), 4 for 17f (or len(pool) if smaller)
    bs = 2 if "33f" in bkey else min(4, len(pool))
    clips = rng.sample(pool, k=bs) if len(pool) >= bs else [rng.choice(pool) for _ in range(bs)]
    return bkey, clips


def train_offline_model(
    tag: str,
    model_kwargs: dict,
    ckpt_out: Path,
    buckets: dict[str, list[dict]],
    val_clips: list[dict],
    steps: int = 2400,
    lr: float = 1.0e-3,
    device: str = "cuda:0",
) -> dict:
    print(f"\n================ TRAIN OFFLINE [{tag}] ({steps} steps, lr={lr}) ================", flush=True)
    t0 = time.perf_counter()
    # Initialize LearnedSigmaSchedule from exact Wan2.2 flow_shift=5.0 8-step grid
    init_sigmas = [1.0, 0.96875, 0.9375, 0.900, 0.8333333, 0.7142857, 0.5555556, 0.3333333, 0.0]
    mk = dict(model_kwargs)
    mk["init_sigmas"] = init_sigmas
    model = NeDODualExpertODESolverV2(**mk).to(device)
    pcounts = model.count_parameters()
    print(f"[{tag}] Params: {pcounts}", flush=True)

    # Separate gentler LR for sigma schedule so schedule adapts smoothly
    sched_params = list(model.sigma_sched.parameters())
    sched_ids = {id(p) for p in sched_params}
    main_params = [p for p in model.parameters() if id(p) not in sched_ids]
    opt = torch.optim.AdamW(
        [{"params": main_params, "lr": lr, "weight_decay": 1e-4},
         {"params": sched_params, "lr": lr * 0.5, "weight_decay": 0.0}],
    )
    rng = random.Random(42 if "inspan" in tag else 43)

    best_val = 1e9
    best_sd = None
    best_metrics = {}

    # Also build a tiny held-out vertical proxy monitor from last 2 vert17 clips? No, monitor val_clips + running vert17 loss!
    vert_losses = []
    for step in range(1, steps + 1):
        model.train()
        # Cosine LR decay with 100-step warmup
        if step <= 100:
            lr_mult = step / 100.0
        else:
            prog = (step - 100) / max(steps - 100, 1)
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr * lr_mult
        opt.param_groups[1]["lr"] = lr * 0.5 * lr_mult

        bkey, clips = sample_balanced_batch(buckets, rng)
        hflip = rng.random() < 0.5
        # 55% learned 8-step sigmas, 45% random 4/6/8/10-step subgrids for step-count robustness!
        use_lsig = (rng.random() < 0.55)
        grid = None if use_lsig else sample_random_subgrid_a14b(rng.choice([4, 6, 8, 10]), total_steps=40)
        state_noise = 0.025 if step > 200 else 0.0

        opt.zero_grad(set_to_none=True)
        loss, st = compute_v2_teacher_batch_loss(
            model, clips, device=device, grid=grid, use_learned_sigmas=use_lsig,
            guidance_scale=3.5, hflip=hflip, state_noise_std=state_noise,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if "vert" in bkey:
            vert_losses.append(st["cum_rmse"])

        if step % 300 == 0 or step == steps:
            val_m = evaluate_v2_offline_val(model, val_clips, device=device)
            v_mean = float(np.mean(vert_losses[-60:])) if vert_losses else 0.0
            score = 0.55 * val_m["8_learned"] + 0.25 * val_m["8_exact"] + 0.20 * val_m["6_exact"]
            sig_str = [round(float(x), 3) for x in model.sigma_sched.get_sigmas().detach().cpu()]
            print(
                f"  [{tag}] step {step:4d}/{steps} ({time.perf_counter()-t0:.0f}s) | "
                f"val 8L={val_m['8_learned']:.4f} 8E={val_m['8_exact']:.4f} 6E={val_m['6_exact']:.4f} 4E={val_m['4_exact']:.4f} | "
                f"vert_tr={v_mean:.4f} | sigs={sig_str}",
                flush=True,
            )
            if score < best_val:
                best_val = score
                best_metrics = dict(val_m)
                best_metrics["step"] = step
                best_metrics["vert_train_rmse"] = round(v_mean, 4)
                best_metrics["learned_sigmas"] = sig_str
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model_kwargs": mk, "state_dict": best_sd, "val_metrics": best_metrics, "param_counts": pcounts}, ckpt_out)
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[{tag}] SAVED best ckpt (step {best_metrics.get('step')}) in {elapsed}s -> {ckpt_out}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return {"elapsed_sec": elapsed, "best_metrics": best_metrics, "param_counts": pcounts}


@torch.no_grad()
def collect_2swap_dagger_round(
    model: NeDODualExpertODESolverV2,
    selected_clips: list[dict],
    eng: Wan22A14BFP8Engine,
    prompt_embs: dict[str, torch.Tensor],
    device: str = "cuda:0",
) -> list[dict]:
    """2-Swap Phase-Batched Live On-Policy Multi-Bucket DAgger Rollout on RTX 4080 (~10 min/round!).

    For each clip, rolls out the student solver LIVE with the real 14B FP8 experts (only 2 total loads!),
    recording exact on-policy `(z_k, v_cond_live, v_uncond_live)` at every step k=0..7 alongside the
    exact teacher target z_teacher(sigma_{k+1}) so the solver learns to recover from its own drift
    across landscape 16:9, vertical 9:16, square 1:1, and 33f clips!
    """
    sigmas = model.sigma_sched.get_sigmas().detach().to(device=device, dtype=torch.float32)
    N = len(sigmas) - 1
    boundary_ts = 900.0
    gs = 3.5

    # Pre-interpolate teacher target latents z_target[0..N] at the learned sigmas for each clip
    rollout_states = []
    for c in selected_clips:
        s_full = c["sigmas"].float()  # [41]
        z_full = c["z_traj"].float()  # [41, 16, T, H, W]
        z_targets = []
        for s_q in sigmas.cpu():
            sq = float(s_q.item())
            if sq >= float(s_full[0]):
                z_targets.append(z_full[0])
            elif sq <= float(s_full[-1]):
                z_targets.append(z_full[-1])
            else:
                idx = int(torch.where(s_full >= sq)[0][-1].item())
                idx = min(idx, len(s_full) - 2)
                w = (float(s_full[idx]) - sq) / max(float(s_full[idx] - s_full[idx + 1]), 1e-6)
                z_targets.append((1.0 - w) * z_full[idx] + w * z_full[idx + 1])
        T_lat = z_full.shape[2]
        off = 6 if T_lat >= 9 else (5 if z_full.shape[3] == 60 and z_full.shape[4] == 60 else 3)
        rollout_states.append({
            "clip": c,
            "offload": off,
            "z_t": z_full[0:1].clone(),  # [1, 16, T, H, W]
            "z_targets": torch.stack(z_targets, dim=0),  # [N+1, 16, T, H, W]
            "hist": SolverHistoryV2(),
            "k": 0,
            "rec_z_in": [],
            "rec_vc": [],
            "rec_vu": [],
            "rec_eid": [],
            "rec_v_hist": [],
            "rec_veff_hist": [],
            "rec_h_hist": [],
            "rec_eid_hist": [],
            "rec_sg_prev": [],
        })

    mgr = DynamicBlockOffloadManager(device)

    for phase, path in [("high", eng.high_path), ("low", eng.low_path)]:
        expert = load_wan22_a14b_fp8_expert(path, device=device, compute_dtype=eng.compute_dtype)
        for st in rollout_states:
            c = st["clip"]
            configure_expert_offload(expert, st["offload"], mgr, device)
            cond_dev = c["condition_20ch"].unsqueeze(0).to(device=device, dtype=torch.float32)
            pe_dev = prompt_embs[c["prompt"]].to(device=device, dtype=eng.compute_dtype)
            ne_dev = prompt_embs[DEFAULT_NEG_PROMPT].to(device=device, dtype=eng.compute_dtype)

            model.to(device)
            z_t = st["z_t"].to(device)
            hist: SolverHistoryV2 = st["hist"]
            hist.v_hist = [x.to(device) for x in hist.v_hist]
            hist.veff_hist = [x.to(device) for x in hist.veff_hist]
            if hist.scale_global is not None:
                hist.scale_global = hist.scale_global.to(device)

            k = st["k"]
            while k < N:
                s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                t_sc = float(s_cur.item() * 1000.0)
                is_low = t_sc < boundary_ts
                if phase == "high" and is_low:
                    break
                eid = 1 if is_low else 0
                vc, vu, _ = run_cfg(expert, z_t, cond_dev, t_sc, pe_dev, ne_dev)

                # Record exact on-policy solver step inputs (CPU float16 to save RAM)
                st["rec_z_in"].append(z_t[0].cpu().to(torch.float16))
                st["rec_vc"].append(vc[0].cpu().to(torch.float16))
                st["rec_vu"].append(vu[0].cpu().to(torch.float16))
                st["rec_eid"].append(eid)
                st["rec_v_hist"].append([x[0].cpu().to(torch.float16) for x in hist.v_hist])
                st["rec_veff_hist"].append([x[0].cpu().to(torch.float16) for x in hist.veff_hist])
                st["rec_h_hist"].append(list(hist.h_hist))
                st["rec_eid_hist"].append(list(hist.eid_hist))
                st["rec_sg_prev"].append(hist.scale_global.cpu().clone() if hist.scale_global is not None else torch.ones(1, 1, 1, 1, 1))

                eid_t = torch.tensor([float(eid)], device=device, dtype=torch.float32)
                z_next, v_eff_actual, s_glob_new, v_cfg = model.step_velocity(
                    z_t=z_t, v_cond=vc, v_uncond=vu,
                    sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                    expert_id=eid_t, guidance_scale=gs,
                    v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                    h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                    scale_global_prev=hist.scale_global,
                )
                h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
                hist.push(v_cfg, v_eff_actual, h_k, eid, s_glob_new, max_his=3)
                z_t = z_next
                k += 1

            st["z_t"] = z_t.cpu()
            st["k"] = k
            hist.v_hist = [x.cpu() for x in hist.v_hist]
            hist.veff_hist = [x.cpu() for x in hist.veff_hist]
            if hist.scale_global is not None:
                hist.scale_global = hist.scale_global.cpu()
            model.to("cpu")
            del cond_dev, pe_dev, ne_dev, z_t
            torch.cuda.empty_cache()

        mgr.detach()
        del expert
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize live rollout endpoint RMSE by bucket
    by_b = {}
    dagger_items = []
    for st in rollout_states:
        rmse = float((st["z_t"][0] - st["z_targets"][-1]).pow(2).mean().sqrt().item())
        bk = st["clip"]["_bucket"]
        by_b.setdefault(bk, []).append(rmse)
        dagger_items.append({
            "bucket": bk,
            "sigmas": sigmas.cpu(),
            "z_targets": st["z_targets"].to(torch.float16),
            "z_in": st["rec_z_in"],
            "vc": st["rec_vc"],
            "vu": st["rec_vu"],
            "eid": st["rec_eid"],
            "v_hist": st["rec_v_hist"],
            "veff_hist": st["rec_veff_hist"],
            "h_hist": st["rec_h_hist"],
            "eid_hist": st["rec_eid_hist"],
            "sg_prev": st["rec_sg_prev"],
            "live_rmse": rmse,
        })
    print("  [DAgger Live Rollout RMSE by Bucket]:", {k: round(float(np.mean(v)), 4) for k, v in sorted(by_b.items())}, flush=True)
    return dagger_items


def train_full_dagger(
    buckets: dict[str, list[dict]],
    val_clips: list[dict],
    rounds: int = 2,
    steps_per_round: int = 700,
    lr: float = 3.0e-4,
    device: str = "cuda:0",
) -> dict:
    print(f"\n================ TRAIN LIVE MULTI-BUCKET DAGGER ({rounds} rounds x {steps_per_round} steps) ================", flush=True)
    t0 = time.perf_counter()
    ck = torch.load(CKPT_FULL_OFF, map_location="cpu", weights_only=False)
    mk = ck["model_kwargs"]
    model = NeDODualExpertODESolverV2(**mk).eval()
    model.load_state_dict(ck["state_dict"], strict=True)

    # Select 20 balanced representative clips for live 2-swap DAgger rollouts:
    # 8 landscape + 8 vertical 17f + 2 square 1:1 + 2 vertical 33f
    sel = []
    for k, pool in sorted(buckets.items()):
        if "land_16x9_17f" in k:
            sel.extend(pool[:8])
        elif "vert_9x16_17f" in k:
            sel.extend(pool[:8])
        elif "square_1x1_17f" in k:
            sel.extend(pool[:2])
        elif "vert_9x16_33f" in k:
            sel.extend(pool[:2])
    print(f"[DAgger] Selected {len(sel)} multi-bucket clips for live 2-swap rollouts.", flush=True)

    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device=device)
    all_prompts = list(dict.fromkeys([c["prompt"] for c in sel] + [DEFAULT_NEG_PROMPT]))
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    all_dagger_pool: list[dict] = []
    round_logs = []
    rng = random.Random(101)

    for r in range(1, rounds + 1):
        tr = time.perf_counter()
        print(f"\n--- DAgger Round {r}/{rounds}: Live 2-Swap Rollout on {len(sel)} Multi-Bucket Clips ---", flush=True)
        model.eval()
        new_items = collect_2swap_dagger_round(model, sel, eng, prompt_embs, device=device)
        all_dagger_pool.extend(new_items)
        mean_live = float(np.mean([x["live_rmse"] for x in new_items]))
        round_logs.append({"round": r, "mean_live_rmse": round(mean_live, 4), "rollout_sec": round(time.perf_counter() - tr, 1)})

        # Fine-tune on 50% on-policy DAgger + 50% offline multi-bucket (prevents catastrophic forgetting!)
        model.to(device)
        # Freeze sigma schedule during DAgger so on-policy sigmas stay aligned
        model.sigma_sched.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr / (1.5 ** (r - 1)), weight_decay=1e-4)

        for step in range(1, steps_per_round + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            if rng.random() < 0.55:
                # Single-clip on-policy DAgger step (matches exact on-policy states across all buckets!)
                item = rng.choice(all_dagger_pool)
                sigmas = item["sigmas"].to(device)
                N = len(sigmas) - 1
                z_targets = item["z_targets"].to(device=device, dtype=torch.float32)
                loss_d = torch.tensor(0.0, device=device)
                for k in range(N):
                    z_in = item["z_in"][k].unsqueeze(0).to(device=device, dtype=torch.float32)
                    vc = item["vc"][k].unsqueeze(0).to(device=device, dtype=torch.float32)
                    vu = item["vu"][k].unsqueeze(0).to(device=device, dtype=torch.float32)
                    eid_t = torch.tensor([float(item["eid"][k])], device=device, dtype=torch.float32)
                    vh = [x.unsqueeze(0).to(device=device, dtype=torch.float32) for x in item["v_hist"][k]]
                    veh = [x.unsqueeze(0).to(device=device, dtype=torch.float32) for x in item["veff_hist"][k]]
                    sg = item["sg_prev"][k].to(device=device, dtype=torch.float32)

                    def _step(_z, _vc, _vu, _sc=sigmas[k:k+1], _sn=sigmas[k+1:k+2], _e=eid_t, _vh=vh, _veh=veh, _hh=item["h_hist"][k], _eh=item["eid_hist"][k], _sg=sg):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            return model.step_velocity(
                                z_t=_z, v_cond=_vc, v_uncond=_vu, sigma=_sc, sigma_next=_sn,
                                expert_id=_e, guidance_scale=3.5,
                                v_hist=_vh, veff_hist=_veh, h_hist=_hh, eid_hist=_eh, scale_global_prev=_sg,
                            )

                    z_pred, _, _, _ = torch.utils.checkpoint.checkpoint(_step, z_in, vc, vu, use_reentrant=False)
                    z_pred = z_pred.float()
                    w = 2.0 if k == N - 1 else 1.0
                    loss_d = loss_d + w * F.mse_loss(z_pred, z_targets[k + 1:k + 2])
                    if k == N - 1:
                        loss_d = loss_d + 0.15 * grad_l1_3d(z_pred, z_targets[N:N + 1])
                loss = loss_d / N
            else:
                _, clips = sample_balanced_batch(buckets, rng)
                loss, _ = compute_v2_teacher_batch_loss(
                    model, clips, device=device, use_learned_sigmas=True,
                    guidance_scale=3.5, hflip=(rng.random() < 0.5), state_noise_std=0.02,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 350 == 0 or step == steps_per_round:
                vm = evaluate_v2_offline_val(model, val_clips, device=device)
                print(f"  [DAgger R{r}] step {step:3d}/{steps_per_round} | val 8L={vm['8_learned']:.4f} 8E={vm['8_exact']:.4f} 6E={vm['6_exact']:.4f}", flush=True)

        model.sigma_sched.requires_grad_(True)
        model.to("cpu")
        del opt
        torch.cuda.empty_cache()

    # Final validation & save
    model.to(device)
    final_val = evaluate_v2_offline_val(model, val_clips, device=device)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"model_kwargs": mk, "state_dict": sd, "val_metrics": final_val, "dagger_rounds": round_logs}, CKPT_FULL_DAG)
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[DAgger] SAVED {CKPT_FULL_DAG} in {elapsed/60:.1f} min | final val={final_val}", flush=True)
    return {"elapsed_sec": elapsed, "rounds": round_logs, "final_val": final_val}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["inspan", "full_offline", "full_dagger", "all"])
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Wan22-v2.1-Train] Running on GPU 0: {gpu_name}", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}"

    buckets, val_clips = load_multibucket_datasets()
    log = json.loads(LOG_JSON.read_text()) if LOG_JSON.exists() else {}

    if args.stage in ("inspan", "all"):
        mk_inspan = dict(
            latent_channels=16, c0=80, c1=128, c2=192, c3=224, cond_dim=96,
            boundary_sigma=0.900, n_hi_sched=3, n_lo_sched=5,
            use_inner_refiner=False, inspan_only=True,
        )
        log["v21_inspan"] = train_offline_model(
            "v21_inspan", mk_inspan, CKPT_INSPAN, buckets, val_clips, steps=2400, lr=2.5e-3
        )
        LOG_JSON.write_text(json.dumps(log, indent=2))

    if args.stage in ("full_offline", "all"):
        mk_full = dict(
            latent_channels=16, c0=80, c1=128, c2=192, c3=224, cond_dim=96,
            boundary_sigma=0.900, n_hi_sched=3, n_lo_sched=5,
            use_inner_refiner=False,
            scale_on_vms=True, nonneg_hf_guard=True, aspect_invariant_attn=True, inspan_only=False,
        )
        log["v21_full_offline"] = train_offline_model(
            "v21_full_offline", mk_full, CKPT_FULL_OFF, buckets, val_clips, steps=2400, lr=9.0e-4
        )
        LOG_JSON.write_text(json.dumps(log, indent=2))

    if args.stage in ("full_dagger", "all"):
        log["v21_full_dagger"] = train_full_dagger(
            buckets, val_clips, rounds=2, steps_per_round=700, lr=3.0e-4
        )
        LOG_JSON.write_text(json.dumps(log, indent=2))

    print(f"[Wan22-v2.1-Train] Stage '{args.stage}' COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
