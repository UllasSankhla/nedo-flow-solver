"""End-to-End NeDO-Solver v2 Pipeline for MiniMax-H3 (33B INT8 ConvRot Omni Video+Audio).

Implements all 5 NeDO v2 upgrades jointly for FL2VA (I2V + Stereo Audio) AND T2VA:
  1. Expanded Joint Dataset: 48 strictly disjoint DAVIS FL2VA I2V + 20 T2VA train clips (68 train + 8 val)
     + 2-Round On-Policy NeDO DAgger Replay (live 33B rollouts, 0 DiT backprop!).
  2. Full h_his=3 Shared-RMS Velocity & Scale-Normalized Effective Displacement History (Learned L-BFGS)
     for BOTH 24-ch 5D Video and 32-ch 1D Stereo Audio.
  3. High-Capacity Regime-Split Video Solvers (Solver_Hi for sigma_v >= 0.923 + Solver_Lo for sigma_v < 0.923,
     3.80M params each) + Mode-Aware 1-bit `is_i2v` FiLM & Frame-0 Keyframe Mask + Upgraded 1.65M 1D ConvNeXt
     Audio Solver (~9.41M total, ~7.8 ms/step BF16 combined!).
  4. Co-Optimized Coupled Video (shift=12) + Audio (shift=3) Learned Sigma Schedules for 8st, 6st, AND 4st.
  5. Interleaved Interior-Exact Safeguards + 24-ch NeDOLatentInnerRefiner (K=4 iters, ~5ms, 0 DiT calls)
     trained jointly with Frozen BF16 Video VAE + Frozen VGG-16 (relu1_2..relu4_3) + Local Patch Gram on Solver_Lo.

Stages:
  collect       -> Collect 48 train + 4 val 30-step FL2VA I2V teacher clips (reuse 24 T2VA clips)
  train_offline -> Train NeDOOmniODESolverV2 offline + learned 8/6/4-step sigmas on 68 mixed clips
  dagger        -> 2-round On-Policy NeDO DAgger Replay (live 33B DiT rollouts on all 68 clips)
  sharpen       -> Freeze Solver_Hi/Audio/Sigmas; sharpen Solver_Lo + 24-ch InnerRefiner via VGG-16 Patch-Gram
  eval          -> Strictly unseen benchmark: 6 I2V 384p + 3 I2V 512p zero-shot + 6 T2VA 384p
  all           -> Run all 5 stages end-to-end
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nedo_diff.minimax_h3_engine import (
    decode_minimax_h3_video,
    encode_fl2va_qwen3vl_int8,
    encode_minimax_h3_keyframe,
    load_minimax_h3_dit,
    load_minimax_h3_video_vae,
)
from nedo_diff.ode_solver import NeDOOmniODESolver, make_minimax_h3_sigmas
from nedo_diff.ode_solver_omni_v2 import MINIMAX_SIGMA_SPLIT, NeDOOmniODESolverV2
from nedo_diff.ode_solver_v2 import SolverHistoryV2
from nedo_diff.perceptual_loss import VGG16PerceptualTextureLoss
from nedo_diff.video_viz import save_video_comparison_strip
from scripts.collect_wan_trajectories import TEST_PROMPTS, TRAIN_PROMPTS, VAL_PROMPTS
from scripts.collect_wan22_i2v_trajectories import TEST_CASES, VAL_CASES
from scripts.eval_nedo_solver import compute_sharpness, compute_ssim_video, compute_temporal_l1, save_side_by_side_gif
from scripts.run_wan22_a14b_fp8_pipeline import _save_zoom_detail_strip
from scripts.run_wan22_a14b_v2_pipeline import ALL_V2_TRAIN_CASES, grad_l1_3d


DAVIS_ROOT = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")
T2VA_TRAJ_DIR = Path("/mnt/disk2/deflow/data/minimax_h3_trajs")
I2V_TRAJ_DIR = Path("/mnt/disk2/deflow/data/minimax_h3_v2_i2v_trajs")
DAGGER_DIR = Path("/mnt/disk2/deflow/data/minimax_h3_v2_dagger")
OUT_DIR = Path("/mnt/disk2/deflow/outputs")
CKPT_DIR = Path("/mnt/disk2/deflow/checkpoints")

CKPT_V1_SHARP = OUT_DIR / "nedo_solver_minimax_h3_sharp_ckpt.pt"
CKPT_V2_OFFLINE = CKPT_DIR / "nedo_solver_v2_minimax_h3_offline.pt"
CKPT_V2_DAGGER = CKPT_DIR / "nedo_solver_v2_minimax_h3_dagger.pt"
CKPT_V2_SHARP = CKPT_DIR / "nedo_solver_v2_minimax_h3_sharp.pt"
EVAL_V2_JSON = OUT_DIR / "minimax_h3_v2_eval.json"

H3_SUBGRIDS = {
    "10_exact": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
    "8_exact":  [0, 4, 8, 12, 15, 19, 23, 27, 30],
    "6_exact":  [0, 5, 10, 15, 20, 25, 30],
    "4_exact":  [0, 8, 15, 23, 30],
}


def sample_random_subgrid_h3(num_steps: int, total_steps: int = 30) -> list[int]:
    u = torch.sort(torch.rand(num_steps - 1)).values
    p = random.uniform(0.80, 1.30)
    pts = (u.pow(p) * (total_steps - 1)).round().long().tolist()
    grid = [0]
    for x in pts:
        x = max(grid[-1] + 1, min(total_steps - (num_steps - len(grid)), int(x)))
        grid.append(x)
    grid.append(total_steps)
    return grid


def interpolate_h3_teacher(
    z_traj: torch.Tensor,      # [31, B, ...]
    v_traj: torch.Tensor,      # [30, B, ...]
    sigmas_full: torch.Tensor, # [31] decreasing 1.0 -> 0.0
    query_sigmas: torch.Tensor,# [N+1] differentiable 1.0 -> 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably interpolate 30-step MiniMax-H3 teacher (z*, v*) at arbitrary learned sigmas."""
    N = len(query_sigmas) - 1
    sf = sigmas_full.detach()
    z_list, v_list = [], []
    for k in range(N + 1):
        s_q = query_sigmas[k]
        if k == 0:
            z_list.append(z_traj[0])
        elif k == N:
            z_list.append(z_traj[-1])
        else:
            s_val = float(s_q.detach().item())
            idx = int(torch.searchsorted(-sf, torch.tensor(-s_val, device=sf.device)).item())
            i1 = max(1, min(len(sf) - 1, idx))
            i0 = i1 - 1
            denom = (sf[i0] - sf[i1]).clamp(min=1e-6)
            w = ((sf[i0] - s_q) / denom).clamp(0.0, 1.0)
            z_list.append((1.0 - w) * z_traj[i0] + w * z_traj[i1])

        if k < N:
            s_val = float(s_q.detach().item())
            sf_v = sf[:-1]  # [30]
            idx = int(torch.searchsorted(-sf_v, torch.tensor(-s_val, device=sf.device)).item())
            j1 = max(0, min(len(sf_v) - 1, idx))
            j0 = max(0, j1 - 1)
            if j0 == j1:
                v_list.append(v_traj[j0])
            else:
                denom = (sf_v[j0] - sf_v[j1]).clamp(min=1e-6)
                w = ((sf_v[j0] - s_q) / denom).clamp(0.0, 1.0)
                v_list.append((1.0 - w) * v_traj[j0] + w * v_traj[j1])
    return torch.stack(z_list, dim=0), torch.stack(v_list, dim=0)


def _install_diff_ck_proxy() -> None:
    """Install differentiable pure-PyTorch rms_rope_split_half proxy on comfy.quant_ops.ck for Stage-4 VAE backprop."""
    qops = sys.modules.get("comfy.quant_ops")
    if qops is None or getattr(qops.ck, "_is_diff_proxy", False):
        return

    class _DiffCKProxy:
        _is_diff_proxy = True

        def __init__(self, orig):
            self._orig = orig

        def __getattr__(self, name):
            return getattr(self._orig, name)

        def rms_rope_split_half(self, q, k, freqs, qk_scale, epsilon=1e-6, rot_dim=None):
            if qk_scale.ndim == 2 and qk_scale.shape[0] == 2:
                wq, wk = qk_scale[0], qk_scale[1]
            else:
                wq = wk = qk_scale
            q_n = F.rms_norm(q, (q.shape[-1],), wq.to(q.dtype), epsilon)
            k_n = F.rms_norm(k, (k.shape[-1],), wk.to(k.dtype), epsilon)
            rd = rot_dim if rot_dim is not None else freqs.shape[-3] * 2
            half = rd // 2
            c = freqs[..., 0, 0].to(q_n.dtype)
            s = freqs[..., 1, 0].to(q_n.dtype)

            def _rot(t):
                t_r, t_p = t[..., :rd], t[..., rd:]
                t1, t2 = t_r[..., :half], t_r[..., half:]
                out_r = torch.cat([t1 * c - t2 * s, t1 * s + t2 * c], dim=-1)
                return torch.cat([out_r, t_p], dim=-1) if t_p.shape[-1] > 0 else out_r

            return _rot(q_n), _rot(k_n)

    qops.ck = _DiffCKProxy(qops.ck)


# ==============================================================================
# STAGE 1: COLLECT 48 TRAIN + 4 VAL 30-STEP FL2VA I2V TEACHER TRAJECTORIES
# ==============================================================================

def stage_collect(num_train: int = 48) -> None:
    print(f"\n=== STAGE 1: MINIMAX-H3 FL2VA (I2V+AUDIO) 30-STEP COLLECTION ({num_train} train + 4 val) ===", flush=True)
    I2V_TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    H, W, T_lat, T_aud = 384, 640, 5, 28  # 17f video + matching audio len (same as T2VA cache!)

    selected_train = ALL_V2_TRAIN_CASES[:num_train]
    test_seqs = {s for s, _ in TEST_CASES}
    for s, _ in selected_train + list(VAL_CASES):
        assert s not in test_seqs, f"LEAKAGE DETECTED: {s} is in TEST_CASES!"

    all_specs = (
        [("train", i, seq, prompt, 7000 + i) for i, (seq, prompt) in enumerate(selected_train)]
        + [("val", i, seq, prompt, 7500 + i) for i, (seq, prompt) in enumerate(VAL_CASES)]
    )

    vl_cache_path = I2V_TRAJ_DIR / "fl2va_vl_cache.pt"
    kf_cache_path = I2V_TRAJ_DIR / "fl2va_kf_cache.pt"
    vl_cache = torch.load(vl_cache_path, map_location="cpu", weights_only=False) if vl_cache_path.exists() else {}
    kf_cache = torch.load(kf_cache_path, map_location="cpu", weights_only=False) if kf_cache_path.exists() else {}

    # 1a. Encode missing multimodal (Image + Prompt) inputs via Qwen3-VL-32B INT8
    missing_vl = [(seq, prompt, Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB"))
                  for _, _, seq, prompt, _ in all_specs if seq not in vl_cache]
    if missing_vl:
        t0 = time.perf_counter()
        new_vl = encode_fl2va_qwen3vl_int8(missing_vl, device=device)
        vl_cache.update(new_vl)
        torch.save(vl_cache, vl_cache_path)
        print(f"Encoded {len(missing_vl)} FL2VA multimodal items via Qwen3-VL-32B in {time.perf_counter()-t0:.1f}s", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    # 1b. Encode missing Frame-0 keyframes via MiniMax-H3 Video VAE
    missing_kf = [seq for _, _, seq, _, _ in all_specs if seq not in kf_cache]
    if missing_kf:
        t0 = time.perf_counter()
        vae, _, _ = load_minimax_h3_video_vae(device=device)
        for seq in missing_kf:
            img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
            kf_cache[seq] = encode_minimax_h3_keyframe(vae, img, H, W, seed=42).cpu()
        torch.save(kf_cache, kf_cache_path)
        del vae
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Encoded {len(missing_kf)} keyframes via Video VAE in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1c. Collect missing 30-step teacher trajectories with frozen 33B MiniMax-H3 DiT
    todo = [(sp, idx, seq, pr, sd) for sp, idx, seq, pr, sd in all_specs
            if not (I2V_TRAJ_DIR / f"{sp}_{idx:02d}_{seq}.pt").exists()]
    if not todo:
        print("All 52 FL2VA I2V teacher trajectories already collected!", flush=True)
        return

    dit = load_minimax_h3_dit(device=device)
    sv30, _ = make_minimax_h3_sigmas(31, shift=12.0)
    sa30, _ = make_minimax_h3_sigmas(31, shift=3.0)

    t_all0 = time.perf_counter()
    for n_i, (split, idx, seq, prompt, seed) in enumerate(todo):
        t0 = time.perf_counter()
        refined = dit.refine_text(vl_cache[seq]["embeds"].to(device))
        tags = vl_cache[seq]["token_tags"]
        kf = kf_cache[seq].to(device)

        gen_v = torch.Generator(device=device).manual_seed(seed)
        gen_a = torch.Generator(device=device).manual_seed(seed + 1000)
        zv = torch.randn((1, 24, T_lat, H // 16, W // 16), generator=gen_v, device=device, dtype=torch.float32)
        za = torch.randn((1, 32, 2, T_aud), generator=gen_a, device=device, dtype=torch.float32)

        zv_list = [zv[0].cpu().to(torch.float16)]
        vv_list = []
        za_list = [za[0].cpu().to(torch.float16)]
        va_list = []

        with torch.no_grad():
            for k in range(30):
                sv0, sv1 = float(sv30[k].item()), float(sv30[k + 1].item())
                sa0, sa1 = float(sa30[k].item()), float(sa30[k + 1].item())
                vv, va = dit.forward_fl2va(zv, za, refined, tags, kf, sv0, sa0)
                vv_list.append(vv[0].cpu().to(torch.float16))
                va_list.append(va[0].cpu().to(torch.float16))
                zv = zv + (sv0 - sv1) * vv
                za = za + (sa0 - sa1) * va
                zv_list.append(zv[0].cpu().to(torch.float16))
                za_list.append(za[0].cpu().to(torch.float16))

        out_p = I2V_TRAJ_DIR / f"{split}_{idx:02d}_{seq}.pt"
        torch.save(
            {
                "split": split,
                "idx": idx,
                "seq": seq,
                "prompt": prompt,
                "seed": seed,
                "is_i2v": True,
                "sv": sv30.cpu(),
                "sa": sa30.cpu(),
                "zv_traj": torch.stack(zv_list, dim=0),
                "vv_traj": torch.stack(vv_list, dim=0),
                "za_traj": torch.stack(za_list, dim=0),
                "va_traj": torch.stack(va_list, dim=0),
            },
            out_p,
        )
        dt = time.perf_counter() - t0
        if (n_i + 1) % 5 == 0 or n_i == len(todo) - 1:
            print(f"  [{n_i+1:2d}/{len(todo)}] {out_p.name} ({dt:.2f}s) | elapsed={time.perf_counter()-t_all0:.1f}s", flush=True)

    del dit
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Stage 1 COMPLETE in {time.perf_counter()-t_all0:.1f}s!", flush=True)


# ==============================================================================
# SHARED TRAINING HELPERS (ROLLOUT LOSS + VALIDATION)
# ==============================================================================

def _load_joint_datasets() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    i2v_tr = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(I2V_TRAJ_DIR.glob("train_*.pt"))]
    i2v_va = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(I2V_TRAJ_DIR.glob("val_*.pt"))]
    t2v_tr = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(T2VA_TRAJ_DIR.glob("train_*.pt"))]
    t2v_va = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(T2VA_TRAJ_DIR.glob("val_*.pt"))]
    for c in i2v_tr + i2v_va:
        c["is_i2v"] = True
    for c in t2v_tr + t2v_va:
        c["is_i2v"] = False
    return i2v_tr, i2v_va, t2v_tr, t2v_va


def rollout_omni_v2_loss(
    model: NeDOOmniODESolverV2,
    clip: dict,
    device: str,
    grid: list[int] | None = None,
    use_learned_n: int | None = None,
    hflip: bool = False,
    noise_std: float = 0.0,
    use_ckpt: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Unrolled multi-step loss for NeDOOmniODESolverV2 with BF16 autocast + per-step gradient checkpointing."""
    is_i2v_f = 1.0 if clip.get("is_i2v", False) else 0.0
    sv_full = clip["sv"].to(device=device, dtype=torch.float32)
    sa_full = clip["sa"].to(device=device, dtype=torch.float32)

    if use_learned_n is not None:
        sv_q, sa_q = model.get_learned_sigmas(use_learned_n)
        zv_full = clip["zv_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)  # [31, 1, 24, 5, 24, 40]
        vv_full = clip["vv_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)
        za_full = clip["za_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)  # [31, 1, 32, 2, 28]
        va_full = clip["va_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)
        zv_sub, vv_sub = interpolate_h3_teacher(zv_full, vv_full, sv_full, sv_q)
        za_sub, va_sub = interpolate_h3_teacher(za_full, va_full, sa_full, sa_q)
        sv_use, sa_use = sv_q, sa_q
    else:
        assert grid is not None
        zv_sub = clip["zv_traj"][grid].unsqueeze(1).to(device=device, dtype=torch.float32)
        vv_sub = clip["vv_traj"][grid[:-1]].unsqueeze(1).to(device=device, dtype=torch.float32)
        za_sub = clip["za_traj"][grid].unsqueeze(1).to(device=device, dtype=torch.float32)
        va_sub = clip["va_traj"][grid[:-1]].unsqueeze(1).to(device=device, dtype=torch.float32)
        sv_use = sv_full[grid]
        sa_use = sa_full[grid]

    N = len(sv_use) - 1
    # Audio: [N+1, 1, 32, 2, T_a] -> [N+1, 2, 32, T_a]
    za_sub = za_sub.permute(0, 1, 3, 2, 4).reshape(N + 1, 2, 32, -1)
    va_sub = va_sub.permute(0, 1, 3, 2, 4).reshape(N, 2, 32, -1)

    if hflip:
        zv_sub = zv_sub.flip(-1)
        vv_sub = vv_sub.flip(-1)

    vhist = SolverHistoryV2()
    ahist = SolverHistoryV2()

    zv_cum = zv_sub[0]
    za_cum = za_sub[0]
    lv_step = torch.tensor(0.0, device=device)
    la_step = torch.tensor(0.0, device=device)
    lv_grad = torch.tensor(0.0, device=device)

    for k in range(N):
        sv0 = sv_use[k].view(1)
        sv1 = sv_use[k + 1].view(1)
        hv = (sv0 - sv1).clamp(min=1e-5)

        sa0 = sa_use[k].expand(2)
        sa1 = sa_use[k + 1].expand(2)
        ha = (sa0 - sa1).clamp(min=1e-5)

        zv_in = zv_sub[k]
        za_in = za_sub[k]
        if noise_std > 0.0 and k > 0:
            zv_in = zv_in + (noise_std * float(hv.detach().item())) * torch.randn_like(zv_in)
            za_in = za_in + (noise_std * 0.5 * float(ha[0].detach().item())) * torch.randn_like(za_in)

        cur_rid = 1 if float(sv0.detach().item()) < model.sigma_split else 0
        rid_t = torch.tensor([float(cur_rid)], device=device, dtype=torch.float32)

        # Snapshot histories as detached tensors for clean gradient checkpointing
        vh_snap = [t.detach() for t in vhist.v_hist]
        veh_snap = [t.detach() for t in vhist.veff_hist]
        hh_snap = list(vhist.h_hist)
        rh_snap = list(vhist.eid_hist)
        sgv_snap = vhist.scale_global.detach() if vhist.scale_global is not None else None

        ah_snap = [t.detach() for t in ahist.v_hist]
        aeh_snap = [t.detach() for t in ahist.veff_hist]
        ahh_snap = list(ahist.h_hist)
        sga_snap = ahist.scale_global.detach() if ahist.scale_global is not None else None

        def _vid_fn(z_, v_, s0_, s1_, rid_, sg_, _vh=vh_snap, _veh=veh_snap, _hh=hh_snap, _rh=rh_snap):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zn, ve, sg_n = model.step_video(
                    z_t=z_, v_pred=v_, sigma=s0_, sigma_next=s1_,
                    is_i2v=is_i2v_f, v_hist=_vh, veff_hist=_veh,
                    h_hist=_hh, rid_hist=_rh, scale_global_prev=sg_, regime_id=rid_,
                )
            return zn.float(), ve.float(), sg_n.float()

        def _aud_fn(z_, v_, s0_, s1_, sv0_, hv_, sg_, _ah=ah_snap, _aeh=aeh_snap, _ahh=ahh_snap):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zn, ae, sg_n = model.step_audio(
                    z_t=z_, v_pred=v_, sigma=s0_, sigma_next=s1_,
                    sigma_vid=sv0_.expand(2), h_vid=hv_.expand(2),
                    is_i2v=is_i2v_f, v_hist=_ah, veff_hist=_aeh,
                    h_hist=_ahh, scale_global_prev=sg_,
                )
            return zn.float(), ae.float(), sg_n.float()

        if use_ckpt and model.training:
            sgv_in = sgv_snap if sgv_snap is not None else torch.ones((1, 1, 1, 1, 1), device=device)
            sga_in = sga_snap if sga_snap is not None else torch.ones((2, 1, 1), device=device)
            zv_nxt, v_eff, s_v_new = torch.utils.checkpoint.checkpoint(
                _vid_fn, zv_in, vv_sub[k], sv0, sv1, rid_t, sgv_in, use_reentrant=False
            )
            za_nxt, a_eff, s_a_new = torch.utils.checkpoint.checkpoint(
                _aud_fn, za_in, va_sub[k], sa0, sa1, sv0, hv, sga_in, use_reentrant=False
            )
        else:
            zv_nxt, v_eff, s_v_new = _vid_fn(zv_in, vv_sub[k], sv0, sv1, rid_t, sgv_snap)
            za_nxt, a_eff, s_a_new = _aud_fn(za_in, va_sub[k], sa0, sa1, sv0, hv, sga_snap)

        wv = 1.0 / (float(hv.detach().item()) + 0.04)
        wa = 1.0 / (float(ha[0].detach().item()) + 0.04)
        lv_step = lv_step + wv * F.mse_loss(zv_nxt, zv_sub[k + 1])
        la_step = la_step + wa * F.mse_loss(za_nxt, za_sub[k + 1])

        zv_cum = zv_cum + hv.view(1, 1, 1, 1, 1) * v_eff
        za_cum = za_cum + ha.view(2, 1, 1) * a_eff

        if k == N - 1:
            lv_grad = grad_l1_3d(zv_nxt, zv_sub[N]) + grad_l1_3d(zv_cum, zv_sub[N])

        vhist.push(vv_sub[k].detach(), v_eff.detach(), float(hv.detach().item()), cur_rid, s_v_new.detach(), max_his=3)
        ahist.push(va_sub[k].detach(), a_eff.detach(), float(ha[0].detach().item()), 0, s_a_new.detach(), max_his=3)

    lv_end = F.mse_loss(zv_cum, zv_sub[N])
    la_end = F.mse_loss(za_cum, za_sub[N])
    loss = (lv_step / N + 0.70 * lv_end + 0.14 * lv_grad) + 0.35 * (la_step / N + 0.65 * la_end)
    return loss, {
        "loss": float(loss.detach().item()),
        "v_rmse": float(torch.sqrt(lv_end.detach() + 1e-12).item()),
        "a_rmse": float(torch.sqrt(la_end.detach() + 1e-12).item()),
    }


@torch.no_grad()
def evaluate_val_offline(model: NeDOOmniODESolverV2, clips: list[dict], device: str, label: str) -> dict[str, float]:
    model.eval()
    res = {}
    for n in (8, 6, 4):
        vr, ar = [], []
        for c in clips:
            _, st = rollout_omni_v2_loss(model, c, device, use_learned_n=n, use_ckpt=False)
            vr.append(st["v_rmse"])
            ar.append(st["a_rmse"])
        res[f"{label}_{n}st_v"] = float(np.mean(vr))
        res[f"{label}_{n}st_a"] = float(np.mean(ar))
    return res


@torch.no_grad()
def evaluate_euler_val(clips: list[dict], device: str) -> dict[str, float]:
    res = {}
    for gname, grid in [("8", H3_SUBGRIDS["8_exact"]), ("6", H3_SUBGRIDS["6_exact"]), ("4", H3_SUBGRIDS["4_exact"])]:
        vr, ar = [], []
        for c in clips:
            sv = c["sv"].to(device)
            sa = c["sa"].to(device)
            zv = c["zv_traj"][0].to(device=device, dtype=torch.float32)
            za = c["za_traj"][0].to(device=device, dtype=torch.float32)
            for k in range(len(grid) - 1):
                hv = float((sv[grid[k]] - sv[grid[k + 1]]).item())
                ha = float((sa[grid[k]] - sa[grid[k + 1]]).item())
                zv = zv + hv * c["vv_traj"][grid[k]].to(device=device, dtype=torch.float32)
                za = za + ha * c["va_traj"][grid[k]].to(device=device, dtype=torch.float32)
            vr.append(float(torch.sqrt(F.mse_loss(zv, c["zv_traj"][-1].to(device=device, dtype=torch.float32)) + 1e-12).item()))
            ar.append(float(torch.sqrt(F.mse_loss(za, c["za_traj"][-1].to(device=device, dtype=torch.float32)) + 1e-12).item()))
        res[f"{gname}st_v"] = float(np.mean(vr))
        res[f"{gname}st_a"] = float(np.mean(ar))
    return res


# ==============================================================================
# STAGE 2: OFFLINE MULTI-GRID TRAINING + COUPLED LEARNED SIGMAS
# ==============================================================================

def stage_train_offline(steps: int = 2400, lr: float = 3e-4, sched_lr: float = 8e-3) -> None:
    print(f"\n=== STAGE 2: OFFLINE TRAINING NeDOOmniODESolverV2 ({steps} steps, 68 train + 8 val) ===", flush=True)
    device = "cuda:0"
    torch.manual_seed(2026)
    random.seed(2026)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    i2v_tr, i2v_va, t2v_tr, t2v_va = _load_joint_datasets()
    print(f"Loaded datasets: I2V={len(i2v_tr)} train / {len(i2v_va)} val | T2VA={len(t2v_tr)} train / {len(t2v_va)} val", flush=True)

    eu_i2v = evaluate_euler_val(i2v_va, device)
    eu_t2v = evaluate_euler_val(t2v_va, device)
    print(f"Euler Val Baseline I2V : 8st={eu_i2v['8st_v']:.4f}/{eu_i2v['8st_a']:.4f} | 6st={eu_i2v['6st_v']:.4f}/{eu_i2v['6st_a']:.4f} | 4st={eu_i2v['4st_v']:.4f}/{eu_i2v['4st_a']:.4f}", flush=True)
    print(f"Euler Val Baseline T2VA: 8st={eu_t2v['8st_v']:.4f}/{eu_t2v['8st_a']:.4f} | 6st={eu_t2v['6st_v']:.4f}/{eu_t2v['6st_a']:.4f} | 4st={eu_t2v['4st_v']:.4f}/{eu_t2v['4st_a']:.4f}", flush=True)

    model_kwargs = dict(
        video_channels=24, audio_channels=32,
        c0=80, c1=128, c2=192, c3=224, cond_dim=96,
        audio_c0=96, audio_c1=144, audio_c2=192, audio_cond_dim=64,
        sigma_split=MINIMAX_SIGMA_SPLIT, drop_path=0.05,
        use_inner_refiner=True, refiner_iters=4,
    )
    model = NeDOOmniODESolverV2(**model_kwargs).to(device)
    print(f"NeDOOmniODESolverV2 params: {model.count_parameters()}", flush=True)

    # Freeze inner_refiner in Stage 2 (trained with VGG-16 + VAE in Stage 4!)
    if model.inner_refiner is not None:
        model.inner_refiner.requires_grad_(False)

    sched_params = list(model.sched_8.parameters()) + list(model.sched_6.parameters()) + list(model.sched_4.parameters())
    sched_ids = {id(p) for p in sched_params}
    net_params = [p for p in model.parameters() if p.requires_grad and id(p) not in sched_ids]

    opt = torch.optim.AdamW(
        [
            {"params": net_params, "lr": lr, "weight_decay": 1e-4},
            {"params": sched_params, "lr": sched_lr, "weight_decay": 0.0},
        ]
    )

    def lr_lambda(step: int) -> float:
        warm = 120
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, steps - warm)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = 1e9
    t0 = time.perf_counter()
    running_v, running_a = [], []

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # Accumulate 2 clips per optimizer update (1 I2V + 1 I2V/T2VA at 70%/30% mix)
        step_loss = 0.0
        for b_i in range(2):
            use_i2v = (b_i == 0) or (random.random() < 0.45)
            clip = random.choice(i2v_tr if use_i2v else t2v_tr)
            hflip = random.random() < 0.5
            noise_std = 0.03 if step > 200 else 0.0

            r = random.random()
            if r < 0.28:
                loss, st = rollout_omni_v2_loss(model, clip, device, use_learned_n=6, hflip=hflip, noise_std=noise_std)
            elif r < 0.52:
                loss, st = rollout_omni_v2_loss(model, clip, device, use_learned_n=8, hflip=hflip, noise_std=noise_std)
            elif r < 0.70:
                loss, st = rollout_omni_v2_loss(model, clip, device, use_learned_n=4, hflip=hflip, noise_std=noise_std)
            elif r < 0.85:
                gname = random.choice(["10_exact", "8_exact", "6_exact", "4_exact"])
                loss, st = rollout_omni_v2_loss(model, clip, device, grid=H3_SUBGRIDS[gname], hflip=hflip, noise_std=noise_std)
            else:
                n_r = random.choice([5, 6, 7, 8, 9, 10])
                loss, st = rollout_omni_v2_loss(model, clip, device, grid=sample_random_subgrid_h3(n_r), hflip=hflip, noise_std=noise_std)

            (loss * 0.5).backward()
            step_loss += st["loss"] * 0.5
            running_v.append(st["v_rmse"])
            running_a.append(st["a_rmse"])

        torch.nn.utils.clip_grad_norm_(net_params, 1.0)
        torch.nn.utils.clip_grad_norm_(sched_params, 0.5)
        opt.step()
        lr_sched.step()

        if step % 200 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:4d}/{steps} | train v_rmse={np.mean(running_v[-100:]):.4f} "
                f"a_rmse={np.mean(running_a[-100:]):.4f} | lr={lr_sched.get_last_lr()[0]:.2e} | {dt:.1f}s",
                flush=True,
            )

        if step % 400 == 0 or step == steps:
            vi = evaluate_val_offline(model, i2v_va, device, "i2v")
            vt = evaluate_val_offline(model, t2v_va, device, "t2v")
            score = (
                0.40 * vi["i2v_6st_v"] + 0.25 * vi["i2v_8st_v"] + 0.15 * vi["i2v_4st_v"]
                + 0.12 * vt["t2v_6st_v"] + 0.08 * vt["t2v_8st_v"]
            )
            sv6, sa6 = model.get_learned_sigmas(6)
            print(
                f"  [VAL@{step}] I2V(8/6/4): {vi['i2v_8st_v']:.4f}/{vi['i2v_6st_v']:.4f}/{vi['i2v_4st_v']:.4f} "
                f"(a: {vi['i2v_6st_a']:.4f}) | T2VA(8/6/4): {vt['t2v_8st_v']:.4f}/{vt['t2v_6st_v']:.4f}/{vt['t2v_4st_v']:.4f} "
                f"| score={score:.4f}",
                flush=True,
            )
            print(f"    learned_6 V={[round(float(x),3) for x in sv6.detach()]} A={[round(float(x),3) for x in sa6.detach()]}", flush=True)
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "stage": "offline",
                        "step": step,
                        "best_score": best_score,
                        "model_kwargs": model_kwargs,
                        "state_dict": model.state_dict(),
                        "val_i2v": vi,
                        "val_t2v": vt,
                        "euler_val_i2v": eu_i2v,
                        "euler_val_t2v": eu_t2v,
                    },
                    CKPT_V2_OFFLINE,
                )
                print(f"    -> Saved BEST offline checkpoint to {CKPT_V2_OFFLINE} (score={best_score:.4f})", flush=True)

    print(f"Stage 2 COMPLETE in {time.perf_counter()-t0:.1f}s | best_score={best_score:.4f}", flush=True)


# ==============================================================================
# STAGE 3: 2-ROUND ON-POLICY NeDO DAGGER REPLAY (ZERO DIT BACKPROP!)
# ==============================================================================

def _dagger_step_loss(model: NeDOOmniODESolverV2, rec: dict, device: str, hflip: bool = False) -> tuple[torch.Tensor, float, float]:
    """Detached single-step on-policy NeDO DAgger loss on live student-visited states."""
    is_i2v_f = 1.0 if rec["is_i2v"] else 0.0
    sv = rec["sv"].to(device=device, dtype=torch.float32)
    sa = rec["sa"].to(device=device, dtype=torch.float32)
    N = len(sv) - 1

    zv_stu = rec["zv_stu"].unsqueeze(1).to(device=device, dtype=torch.float32)  # [N+1, 1, 24, 5, 24, 40]
    vv_stu = rec["vv_stu"].unsqueeze(1).to(device=device, dtype=torch.float32)
    zv_tgt = rec["zv_tgt"].unsqueeze(1).to(device=device, dtype=torch.float32)

    za_stu = rec["za_stu"].unsqueeze(1).to(device=device, dtype=torch.float32).permute(0, 1, 3, 2, 4).reshape(N + 1, 2, 32, -1)
    va_stu = rec["va_stu"].unsqueeze(1).to(device=device, dtype=torch.float32).permute(0, 1, 3, 2, 4).reshape(N, 2, 32, -1)
    za_tgt = rec["za_tgt"].unsqueeze(1).to(device=device, dtype=torch.float32).permute(0, 1, 3, 2, 4).reshape(N + 1, 2, 32, -1)

    if hflip:
        zv_stu = zv_stu.flip(-1)
        vv_stu = vv_stu.flip(-1)
        zv_tgt = zv_tgt.flip(-1)

    vhist = SolverHistoryV2()
    ahist = SolverHistoryV2()
    lv_step = torch.tensor(0.0, device=device)
    la_step = torch.tensor(0.0, device=device)
    lv_grad = torch.tensor(0.0, device=device)
    zv_cum = zv_stu[0]
    za_cum = za_stu[0]

    for k in range(N):
        sv0, sv1 = sv[k].view(1), sv[k + 1].view(1)
        hv = (sv0 - sv1).clamp(min=1e-5)
        sa0, sa1 = sa[k].expand(2), sa[k + 1].expand(2)
        ha = (sa0 - sa1).clamp(min=1e-5)
        cur_rid = 1 if float(sv0.item()) < model.sigma_split else 0
        rid_t = torch.tensor([float(cur_rid)], device=device, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zv_nxt, v_eff, s_v_new = model.step_video(
                z_t=zv_stu[k], v_pred=vv_stu[k], sigma=sv0, sigma_next=sv1,
                is_i2v=is_i2v_f, v_hist=vhist.v_hist, veff_hist=vhist.veff_hist,
                h_hist=vhist.h_hist, rid_hist=vhist.eid_hist,
                scale_global_prev=vhist.scale_global, regime_id=rid_t,
            )
            za_nxt, a_eff, s_a_new = model.step_audio(
                z_t=za_stu[k], v_pred=va_stu[k], sigma=sa0, sigma_next=sa1,
                sigma_vid=sv0.expand(2), h_vid=hv.expand(2),
                is_i2v=is_i2v_f, v_hist=ahist.v_hist, veff_hist=ahist.veff_hist,
                h_hist=ahist.h_hist, scale_global_prev=ahist.scale_global,
            )
        zv_nxt, v_eff, s_v_new = zv_nxt.float(), v_eff.float(), s_v_new.float()
        za_nxt, a_eff, s_a_new = za_nxt.float(), a_eff.float(), s_a_new.float()

        wv = 1.0 / (float(hv.item()) + 0.04)
        wa = 1.0 / (float(ha[0].item()) + 0.04)
        lv_step = lv_step + wv * F.mse_loss(zv_nxt, zv_tgt[k + 1])
        la_step = la_step + wa * F.mse_loss(za_nxt, za_tgt[k + 1])
        zv_cum = zv_cum + hv.view(1, 1, 1, 1, 1) * v_eff
        za_cum = za_cum + ha.view(2, 1, 1) * a_eff
        if k == N - 1:
            lv_grad = grad_l1_3d(zv_nxt, zv_tgt[N]) + grad_l1_3d(zv_cum, zv_tgt[N])

        vhist.push(vv_stu[k].detach(), v_eff.detach(), float(hv.item()), cur_rid, s_v_new.detach(), max_his=3)
        ahist.push(va_stu[k].detach(), a_eff.detach(), float(ha[0].item()), 0, s_a_new.detach(), max_his=3)

    lv_end = F.mse_loss(zv_cum, zv_tgt[N])
    la_end = F.mse_loss(za_cum, za_tgt[N])
    loss = (lv_step / N + 0.70 * lv_end + 0.14 * lv_grad) + 0.35 * (la_step / N + 0.65 * la_end)
    return loss, float(torch.sqrt(lv_end.detach() + 1e-12).item()), float(torch.sqrt(la_end.detach() + 1e-12).item())


def stage_dagger(rounds: int = 2, ft_steps_per_round: int = 650, lr: float = 1.2e-4) -> None:
    print(f"\n=== STAGE 3: {rounds}-ROUND ON-POLICY NeDO DAGGER REPLAY (68 LIVE CLIPS, 0 DIT BACKPROP) ===", flush=True)
    device = "cuda:0"
    DAGGER_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(3030)
    random.seed(3030)

    i2v_tr, i2v_va, t2v_tr, t2v_va = _load_joint_datasets()
    vl_cache = torch.load(I2V_TRAJ_DIR / "fl2va_vl_cache.pt", map_location="cpu", weights_only=False)
    kf_cache = torch.load(I2V_TRAJ_DIR / "fl2va_kf_cache.pt", map_location="cpu", weights_only=False)
    t2va_embeds = torch.load(T2VA_TRAJ_DIR / "prompt_embeds.pt", map_location="cpu", weights_only=False)

    ck = torch.load(CKPT_V2_OFFLINE, map_location="cpu", weights_only=False)
    model_kwargs = ck["model_kwargs"]
    model = NeDOOmniODESolverV2(**model_kwargs).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    if model.inner_refiner is not None:
        model.inner_refiner.requires_grad_(False)
    # Keep learned sigmas fixed during DAgger so on-policy trajectories match exact inference grids
    for sch in (model.sched_8, model.sched_6, model.sched_4):
        sch.requires_grad_(False)

    all_dagger_buf: list[dict] = []
    round_metrics: list[dict] = []

    for r_idx in range(1, rounds + 1):
        print(f"\n--- DAgger Round {r_idx}/{rounds}: Live Student Rollout on 48 I2V + 20 T2VA Clips ---", flush=True)
        model.eval()
        dit = load_minimax_h3_dit(device=device)
        t_roll0 = time.perf_counter()

        r_i2v_rmse, r_t2v_rmse, r_aud_rmse = [], [], []
        # Roll out on 48 I2V clips across (6st, 8st, 4st) + 20 T2VA clips across (6st, 8st, 4st)
        step_cycle = [6, 8, 6, 4]
        for ci, clip in enumerate(i2v_tr):
            n_st = step_cycle[(ci + r_idx) % len(step_cycle)]
            seq = clip["seq"]
            refined = dit.refine_text(vl_cache[seq]["embeds"].to(device))
            tags = vl_cache[seq]["token_tags"]
            kf = kf_cache[seq].to(device)
            zv0 = clip["zv_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32)
            za0 = clip["za_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32)

            out = model.sample_minimax_h3(
                dit, refined, zv0, za0, num_steps=n_st,
                use_learned_sigmas=True, token_tags=tags, kf_latent=kf,
                apply_inner_refiner=False, record_trajectory=True,
            )
            sv_q, sa_q = out["sigmas_v"], out["sigmas_a"]
            zv_tgt, _ = interpolate_h3_teacher(
                clip["zv_traj"].unsqueeze(1).float(), clip["vv_traj"].unsqueeze(1).float(),
                clip["sv"].float(), sv_q.float(),
            )
            za_tgt, _ = interpolate_h3_teacher(
                clip["za_traj"].unsqueeze(1).float(), clip["va_traj"].unsqueeze(1).float(),
                clip["sa"].float(), sa_q.float(),
            )
            end_vr = float(torch.sqrt(F.mse_loss(out["z_v"].cpu(), clip["zv_traj"][-1].unsqueeze(0).float()) + 1e-12).item())
            end_ar = float(torch.sqrt(F.mse_loss(out["z_a"].cpu(), clip["za_traj"][-1].unsqueeze(0).float()) + 1e-12).item())
            r_i2v_rmse.append(end_vr)
            r_aud_rmse.append(end_ar)

            all_dagger_buf.append(
                {
                    "is_i2v": True,
                    "n_steps": n_st,
                    "sv": sv_q.cpu(),
                    "sa": sa_q.cpu(),
                    "zv_stu": out["zv_traj"],
                    "vv_stu": out["vv_traj"],
                    "zv_tgt": zv_tgt[:, 0].to(torch.float16),
                    "za_stu": out["za_traj"],
                    "va_stu": out["va_traj"],
                    "za_tgt": za_tgt[:, 0].to(torch.float16),
                }
            )

        for ci, clip in enumerate(t2v_tr):
            n_st = step_cycle[(ci + r_idx) % len(step_cycle)]
            pr = clip["prompt"]
            refined = dit.refine_text(t2va_embeds[pr].to(device))
            zv0 = clip["zv_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32)
            za0 = clip["za_traj"][0].unsqueeze(0).to(device=device, dtype=torch.float32)

            out = model.sample_minimax_h3(
                dit, refined, zv0, za0, num_steps=n_st,
                use_learned_sigmas=True, token_tags=None, kf_latent=None,
                apply_inner_refiner=False, record_trajectory=True,
            )
            sv_q, sa_q = out["sigmas_v"], out["sigmas_a"]
            zv_tgt, _ = interpolate_h3_teacher(
                clip["zv_traj"].unsqueeze(1).float(), clip["vv_traj"].unsqueeze(1).float(),
                clip["sv"].float(), sv_q.float(),
            )
            za_tgt, _ = interpolate_h3_teacher(
                clip["za_traj"].unsqueeze(1).float(), clip["va_traj"].unsqueeze(1).float(),
                clip["sa"].float(), sa_q.float(),
            )
            end_vr = float(torch.sqrt(F.mse_loss(out["z_v"].cpu(), clip["zv_traj"][-1].unsqueeze(0).float()) + 1e-12).item())
            end_ar = float(torch.sqrt(F.mse_loss(out["z_a"].cpu(), clip["za_traj"][-1].unsqueeze(0).float()) + 1e-12).item())
            r_t2v_rmse.append(end_vr)
            r_aud_rmse.append(end_ar)

            all_dagger_buf.append(
                {
                    "is_i2v": False,
                    "n_steps": n_st,
                    "sv": sv_q.cpu(),
                    "sa": sa_q.cpu(),
                    "zv_stu": out["zv_traj"],
                    "vv_stu": out["vv_traj"],
                    "zv_tgt": zv_tgt[:, 0].to(torch.float16),
                    "za_stu": out["za_traj"],
                    "va_stu": out["va_traj"],
                    "za_tgt": za_tgt[:, 0].to(torch.float16),
                }
            )

        del dit
        gc.collect()
        torch.cuda.empty_cache()
        roll_sec = time.perf_counter() - t_roll0
        rm = {
            "round": r_idx,
            "live_i2v_v_rmse": float(np.mean(r_i2v_rmse)),
            "live_t2v_v_rmse": float(np.mean(r_t2v_rmse)),
            "live_aud_rmse": float(np.mean(r_aud_rmse)),
            "roll_sec": roll_sec,
            "buffer_size": len(all_dagger_buf),
        }
        round_metrics.append(rm)
        print(
            f"  Round {r_idx} Live Rollout ({roll_sec:.1f}s) | I2V End-RMSE={rm['live_i2v_v_rmse']:.4f} | "
            f"T2VA End-RMSE={rm['live_t2v_v_rmse']:.4f} | Aud-RMSE={rm['live_aud_rmse']:.4f} | buf={len(all_dagger_buf)}",
            flush=True,
        )

        # Fine-tune solver on 65% on-policy DAgger replay + 35% offline multi-grid anchor
        train_params = [p for p in model.parameters() if p.requires_grad]
        r_lr = lr * (0.65 ** (r_idx - 1))
        opt = torch.optim.AdamW(train_params, lr=r_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps_per_round, eta_min=r_lr * 0.1)

        t_ft0 = time.perf_counter()
        vr_hist = []
        for s in range(1, ft_steps_per_round + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                hflip = random.random() < 0.5
                if random.random() < 0.68:
                    rec = random.choice(all_dagger_buf)
                    loss, vr, _ = _dagger_step_loss(model, rec, device, hflip=hflip)
                else:
                    clip = random.choice(i2v_tr if random.random() < 0.70 else t2v_tr)
                    n_l = random.choice([6, 8, 4])
                    loss, st = rollout_omni_v2_loss(model, clip, device, use_learned_n=n_l, hflip=hflip, noise_std=0.025)
                    vr = st["v_rmse"]
                (loss * 0.5).backward()
                vr_hist.append(vr)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            if s % 200 == 0 or s == ft_steps_per_round:
                print(f"    DAgger R{r_idx} ft {s:3d}/{ft_steps_per_round} | v_rmse={np.mean(vr_hist[-100:]):.4f} | {time.perf_counter()-t_ft0:.1f}s", flush=True)

        vi = evaluate_val_offline(model, i2v_va, device, "i2v")
        vt = evaluate_val_offline(model, t2v_va, device, "t2v")
        print(
            f"  [After DAgger R{r_idx}] Val I2V(8/6/4): {vi['i2v_8st_v']:.4f}/{vi['i2v_6st_v']:.4f}/{vi['i2v_4st_v']:.4f} "
            f"| Val T2VA(8/6/4): {vt['t2v_8st_v']:.4f}/{vt['t2v_6st_v']:.4f}/{vt['t2v_4st_v']:.4f}",
            flush=True,
        )

    # Save DAgger checkpoint (also mirror to outputs/ for convenience)
    torch.save(
        {
            "stage": "dagger",
            "model_kwargs": model_kwargs,
            "state_dict": model.state_dict(),
            "round_metrics": round_metrics,
            "val_i2v": vi,
            "val_t2v": vt,
        },
        CKPT_V2_DAGGER,
    )
    print(f"Stage 3 COMPLETE! Saved DAgger checkpoint to {CKPT_V2_DAGGER}", flush=True)


# ==============================================================================
# STAGE 4: FROZEN VIDEO VAE + VGG-16 PATCH-GRAM + 24-CH INNER REFINER
# ==============================================================================

def stage_sharpen(steps: int = 240, lr_lo: float = 7e-5, lr_ref: float = 3e-4) -> None:
    print(f"\n=== STAGE 4: FROZEN VIDEO VAE + VGG-16 PATCH-GRAM + 24-CH INNER REFINER ({steps} steps) ===", flush=True)
    device = "cuda:0"
    torch.manual_seed(4040)
    random.seed(4040)

    i2v_tr, i2v_va, t2v_tr, t2v_va = _load_joint_datasets()
    ck = torch.load(CKPT_V2_DAGGER, map_location="cpu", weights_only=False)
    model_kwargs = ck["model_kwargs"]
    model = NeDOOmniODESolverV2(**model_kwargs).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)

    # Freeze Solver_Hi, Audio_Solver, and Learned Sigmas; train ONLY Solver_Lo + InnerRefiner!
    model.solver_hi.requires_grad_(False)
    model.audio_solver.requires_grad_(False)
    for sch in (model.sched_8, model.sched_6, model.sched_4):
        sch.requires_grad_(False)
    model.solver_lo.requires_grad_(True)
    assert model.inner_refiner is not None
    model.inner_refiner.requires_grad_(True)

    vae, l_mean, l_std = load_minimax_h3_video_vae(device=device)
    vae = vae.to(device=device, dtype=torch.bfloat16)
    vae.eval()
    vae.requires_grad_(False)
    vae.tiling = False
    _install_diff_ck_proxy()

    vgg_loss = VGG16PerceptualTextureLoss(device=device)
    crop_h, crop_w = 12, 16  # 12x16 latent -> 192x256 RGB (stride 16)

    def decode_crop_m11(z_lat: torch.Tensor, y0: int, x0: int) -> torch.Tensor:
        zc = z_lat[:, :, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
        vid01 = vae.decode(zc.to(torch.bfloat16)).to(device=device, dtype=torch.float32)
        return (vid01 * 2.0 - 1.0).clamp(-1.0, 1.0)

    def forward_video_and_refine(clip: dict, n_steps: int, hflip: bool = False):
        is_i2v_f = 1.0 if clip.get("is_i2v", False) else 0.0
        sv_full = clip["sv"].to(device=device, dtype=torch.float32)
        sv_q, _ = model.get_learned_sigmas(n_steps)
        zv_full = clip["zv_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)
        vv_full = clip["vv_traj"].unsqueeze(1).to(device=device, dtype=torch.float32)
        zv_sub, vv_sub = interpolate_h3_teacher(zv_full, vv_full, sv_full, sv_q.detach())
        if hflip:
            zv_sub = zv_sub.flip(-1)
            vv_sub = vv_sub.flip(-1)

        N = len(sv_q) - 1
        vhist = SolverHistoryV2()
        zv_cum = zv_sub[0]
        l_step = torch.tensor(0.0, device=device)

        for k in range(N):
            sv0 = sv_q[k].detach().view(1)
            sv1 = sv_q[k + 1].detach().view(1)
            hv = (sv0 - sv1).clamp(min=1e-5)
            cur_rid = 1 if float(sv0.item()) < model.sigma_split else 0
            rid_t = torch.tensor([float(cur_rid)], device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if cur_rid == 0:
                    with torch.no_grad():
                        zv_nxt, v_eff, s_v_new = model.step_video(
                            zv_sub[k], vv_sub[k], sv0, sv1, is_i2v=is_i2v_f,
                            v_hist=vhist.v_hist, veff_hist=vhist.veff_hist,
                            h_hist=vhist.h_hist, rid_hist=vhist.eid_hist,
                            scale_global_prev=vhist.scale_global, regime_id=rid_t,
                        )
                else:
                    zv_nxt, v_eff, s_v_new = model.step_video(
                        zv_sub[k], vv_sub[k], sv0, sv1, is_i2v=is_i2v_f,
                        v_hist=vhist.v_hist, veff_hist=vhist.veff_hist,
                        h_hist=vhist.h_hist, rid_hist=vhist.eid_hist,
                        scale_global_prev=vhist.scale_global, regime_id=rid_t,
                    )
            zv_nxt, v_eff, s_v_new = zv_nxt.float(), v_eff.float(), s_v_new.float()
            if cur_rid == 1:
                wv = 1.0 / (float(hv.item()) + 0.04)
                l_step = l_step + wv * F.mse_loss(zv_nxt, zv_sub[k + 1])
            zv_cum = zv_cum + hv.view(1, 1, 1, 1, 1) * v_eff
            vhist.push(vv_sub[k].detach(), v_eff.detach(), float(hv.item()), cur_rid, s_v_new.detach(), max_his=3)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zv_ref = model.refine_final(zv_cum).float()
        l_lat = l_step / max(1, N // 2) + 0.70 * F.mse_loss(zv_ref, zv_sub[N]) + 0.15 * grad_l1_3d(zv_ref, zv_sub[N])
        return l_lat, zv_ref, zv_sub[N]

    @torch.no_grad()
    def eval_sharp(clips: list[dict]) -> dict[str, float]:
        model.eval()
        rmses, percs, grams, sharps = [], [], [], []
        for c in clips:
            _, zr, zt = forward_video_and_refine(c, 6, hflip=False)
            rmses.append(float(torch.sqrt(F.mse_loss(zr, zt) + 1e-12).item()))
            rgb_p = decode_crop_m11(zr, 6, 12)
            rgb_t = decode_crop_m11(zt, 6, 12)
            idxs = [0, rgb_p.shape[2] // 2, rgb_p.shape[2] - 1]
            _, vd = vgg_loss(rgb_p[:, :, idxs], rgb_t[:, :, idxs])
            percs.append(vd["vgg_perc"])
            grams.append(vd["vgg_gram"])
            sharps.append(float(compute_sharpness(((rgb_p + 1.0) * 0.5).clamp(0.0, 1.0).cpu())))
        return {
            "val_rmse": float(np.mean(rmses)),
            "vgg_perc": float(np.mean(percs)),
            "vgg_gram": float(np.mean(grams)),
            "sharp": float(np.mean(sharps)),
        }

    val_mix = i2v_va + t2v_va[:2]
    init_m = eval_sharp(val_mix)
    print(f"  [INIT] val_rmse={init_m['val_rmse']:.4f} | vgg_perc={init_m['vgg_perc']:.4f} | vgg_gram={init_m['vgg_gram']:.5f} | sharp={init_m['sharp']:.1f}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": model.solver_lo.parameters(), "lr": lr_lo, "weight_decay": 1e-4},
            {"params": model.inner_refiner.parameters(), "lr": lr_ref, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_lo * 0.1)

    best_obj = 1e9
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.solver_lo.train()
        model.inner_refiner.train()
        opt.zero_grad(set_to_none=True)

        clip = random.choice(i2v_tr if random.random() < 0.75 else t2v_tr)
        n_st = random.choice([6, 8, 6, 4])
        hflip = random.random() < 0.5
        l_lat, zr, zt = forward_video_and_refine(clip, n_st, hflip=hflip)

        y0 = random.randint(0, zr.shape[3] - crop_h)
        x0 = random.randint(0, zr.shape[4] - crop_w)
        rgb_p = decode_crop_m11(zr, y0, x0)
        with torch.no_grad():
            rgb_t = decode_crop_m11(zt, y0, x0)
        # Focus VGG on middle + late frames (where micro-textures drift most)
        t_len = rgb_p.shape[2]
        f_idxs = sorted({t_len // 3, (2 * t_len) // 3, t_len - 1})
        l_vgg, vd = vgg_loss(rgb_p[:, :, f_idxs], rgb_t[:, :, f_idxs])

        loss = 1.0 * l_lat + 0.35 * l_vgg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.solver_lo.parameters()) + list(model.inner_refiner.parameters()), 1.0)
        opt.step()
        sched.step()

        if step % 40 == 0 or step == steps:
            m = eval_sharp(val_mix)
            obj = m["val_rmse"] + 0.15 * m["vgg_perc"] + 1.5 * m["vgg_gram"]
            print(
                f"  step {step:3d}/{steps} | val_rmse={m['val_rmse']:.4f} | vgg_perc={m['vgg_perc']:.4f} | "
                f"vgg_gram={m['vgg_gram']:.5f} | sharp={m['sharp']:.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if obj < best_obj:
                best_obj = obj
                torch.save(
                    {
                        "stage": "sharp",
                        "step": step,
                        "model_kwargs": model_kwargs,
                        "state_dict": model.state_dict(),
                        "init_sharp_metrics": init_m,
                        "best_sharp_metrics": m,
                    },
                    CKPT_V2_SHARP,
                )
                print(f"    -> Saved BEST sharpened v2 checkpoint to {CKPT_V2_SHARP}", flush=True)

    del vae, vgg_loss
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Stage 4 COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


# ==============================================================================
# STAGE 5: STRICTLY UNSEEN HEAD-TO-HEAD BENCHMARK (I2V 384p + 512p + T2VA 384p)
# ==============================================================================

@torch.no_grad()
def _run_euler(dit, refined, zv0, za0, sv, sa, tags=None, kf=None) -> dict:
    zv, za = zv0.clone(), za0.clone()
    is_i2v = kf is not None and tags is not None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(len(sv) - 1):
        sv0, sv1 = float(sv[k].item()), float(sv[k + 1].item())
        sa0, sa1 = float(sa[k].item()), float(sa[k + 1].item())
        if is_i2v:
            vv, va = dit.forward_fl2va(zv, za, refined, tags, kf, sv0, sa0)
        else:
            vv, va = dit.forward_t2va(zv, za, refined, sv0, sa0)
        zv = zv + (sv0 - sv1) * vv
        za = za + (sa0 - sa1) * va
    torch.cuda.synchronize()
    return {"z_v": zv, "z_a": za, "dit_sec": time.perf_counter() - t0, "solver_ms": 0.0, "refiner_ms": 0.0}


@torch.no_grad()
def _run_v1(dit, solver_v1, refined, zv0, za0, sv, sa, tags=None, kf=None) -> dict:
    dev = zv0.device
    zv, za = zv0.clone(), za0.clone()
    is_i2v = kf is not None and tags is not None
    vp1_v = vp2_v = veff_v = hp_v = sc_v = None
    vp1_a = vp2_a = veff_a = hp_a = sc_a = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dit_sec = 0.0
    solver_ms = 0.0
    for k in range(len(sv) - 1):
        sv0, sv1 = float(sv[k].item()), float(sv[k + 1].item())
        sa0, sa1 = float(sa[k].item()), float(sa[k + 1].item())
        td0 = time.perf_counter()
        if is_i2v:
            vv, va = dit.forward_fl2va(zv, za, refined, tags, kf, sv0, sa0)
        else:
            vv, va = dit.forward_t2va(zv, za, refined, sv0, sa0)
        torch.cuda.synchronize()
        dit_sec += time.perf_counter() - td0

        ts0 = time.perf_counter()
        sv0_t = torch.tensor([sv0], device=dev)
        sv1_t = torch.tensor([sv1], device=dev)
        zv, veff_v_new, sc_v = solver_v1.video_solver.step_velocity(
            z_t=zv, v_cond=vv, v_uncond=vv, sigma=sv0_t, sigma_next=sv1_t, guidance_scale=1.0,
            v_prev1=vp1_v, v_prev2=vp2_v, v_eff_prev=veff_v, h_prev=hp_v, scale_prev=sc_v,
        )
        vp2_v, vp1_v, veff_v = vp1_v, vv, veff_v_new
        hp_v = (sv0_t - sv1_t).clamp(min=1e-5)

        sa0_t = torch.tensor([sa0], device=dev)
        sa1_t = torch.tensor([sa1], device=dev)
        B_a, C_a, Ch_a, T_a = za.shape
        za_2d = za.permute(0, 2, 1, 3).reshape(B_a * Ch_a, C_a, T_a)
        va_2d = va.permute(0, 2, 1, 3).reshape(B_a * Ch_a, C_a, T_a)
        za_n, veff_a_new, sc_a = solver_v1.audio_solver.step_velocity(
            z_t=za_2d, v_pred=va_2d, sigma=sa0_t.expand(B_a * Ch_a), sigma_next=sa1_t.expand(B_a * Ch_a),
            sigma_vid=sv0_t.expand(B_a * Ch_a), h_vid=hp_v.expand(B_a * Ch_a),
            v_prev1=vp1_a, v_prev2=vp2_a, v_eff_prev=veff_a, h_prev=hp_a, scale_prev=sc_a,
        )
        za = za_n.reshape(B_a, Ch_a, C_a, T_a).permute(0, 2, 1, 3).contiguous()
        vp2_a, vp1_a, veff_a = vp1_a, va_2d, veff_a_new
        hp_a = (sa0_t - sa1_t).clamp(min=1e-5).expand(B_a * Ch_a)
        torch.cuda.synchronize()
        solver_ms += (time.perf_counter() - ts0) * 1000.0
    return {"z_v": zv, "z_a": za, "dit_sec": dit_sec, "solver_ms": solver_ms, "refiner_ms": 0.0}


def stage_eval() -> None:
    print("\n=== STAGE 5: STRICTLY UNSEEN BENCHMARK (6 I2V 384p + 3 I2V 512p + 6 T2VA 384p) ===", flush=True)
    device = "cuda:0"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Encode all 6 UNSEEN DAVIS test scenes (Image + Prompt) via Qwen3-VL-32B
    test_vl_path = I2V_TRAJ_DIR / "fl2va_test_vl_cache.pt"
    if test_vl_path.exists():
        test_vl = torch.load(test_vl_path, map_location="cpu", weights_only=False)
    else:
        items = [(seq, prompt, Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")) for seq, prompt in TEST_CASES]
        test_vl = encode_fl2va_qwen3vl_int8(items, device=device)
        torch.save(test_vl, test_vl_path)
        gc.collect()
        torch.cuda.empty_cache()

    t2va_embeds = torch.load(T2VA_TRAJ_DIR / "prompt_embeds.pt", map_location="cpu", weights_only=False)

    # 2. Encode keyframes at 384x640 (all 6) & 512x896 (3 flagship: dog, bmx-trees, surf)
    vae, l_mean, l_std = load_minimax_h3_video_vae(device=device)
    kf_384, kf_512 = {}, {}
    hi_seqs = ("dog", "bmx-trees", "surf")
    for seq, _ in TEST_CASES:
        img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
        kf_384[seq] = encode_minimax_h3_keyframe(vae, img, 384, 640, seed=42).cpu()
        if seq in hi_seqs:
            kf_512[seq] = encode_minimax_h3_keyframe(vae, img, 512, 896, seed=42).cpu()
    vae.to("cpu")
    torch.cuda.empty_cache()

    # 3. Load frozen 33B DiT + v1 sharp + v2 (offline, dagger, sharp)
    dit = load_minimax_h3_dit(device=device)
    ck_v1 = torch.load(CKPT_V1_SHARP, map_location="cpu", weights_only=False)
    v1_sharp = NeDOOmniODESolver(**ck_v1["model_kwargs"]).to(device).eval()
    v1_sharp.load_state_dict(ck_v1["model"])

    def _load_v2(path: Path) -> NeDOOmniODESolverV2:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = NeDOOmniODESolverV2(**ck["model_kwargs"]).to(device).eval()
        m.load_state_dict(ck["state_dict"], strict=True)
        return m

    v2_off = _load_v2(CKPT_V2_OFFLINE)
    v2_dag = _load_v2(CKPT_V2_DAGGER)
    v2_full = _load_v2(CKPT_V2_SHARP)

    sv30, _ = make_minimax_h3_sigmas(31, shift=12.0)
    sa30, _ = make_minimax_h3_sigmas(31, shift=3.0)

    def _run_suite(refined, zv0, za0, tags=None, kf=None) -> dict[str, dict]:
        return {
            "Euler_30_ref": _run_euler(dit, refined, zv0, za0, sv30, sa30, tags, kf),
            "Euler_8": _run_euler(dit, refined, zv0, za0, sv30[H3_SUBGRIDS["8_exact"]], sa30[H3_SUBGRIDS["8_exact"]], tags, kf),
            "NeDO_v1_Sharp_8": _run_v1(dit, v1_sharp, refined, zv0, za0, sv30[H3_SUBGRIDS["8_exact"]], sa30[H3_SUBGRIDS["8_exact"]], tags, kf),
            "NeDO_v2_Offline_8": v2_off.sample_minimax_h3(dit, refined, zv0, za0, num_steps=8, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=False),
            "NeDO_v2_DAgger_8": v2_dag.sample_minimax_h3(dit, refined, zv0, za0, num_steps=8, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=False),
            "NeDO_v2_Full_8": v2_full.sample_minimax_h3(dit, refined, zv0, za0, num_steps=8, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=True),
            "NeDO_v2_Full_8_s12": v2_full.sample_minimax_h3(dit, refined, zv0, za0, num_steps=8, sigmas_v=sv30[H3_SUBGRIDS["8_exact"]], sigmas_a=sa30[H3_SUBGRIDS["8_exact"]], use_learned_sigmas=False, token_tags=tags, kf_latent=kf, apply_inner_refiner=True),
            "Euler_6": _run_euler(dit, refined, zv0, za0, sv30[H3_SUBGRIDS["6_exact"]], sa30[H3_SUBGRIDS["6_exact"]], tags, kf),
            "NeDO_v1_Sharp_6": _run_v1(dit, v1_sharp, refined, zv0, za0, sv30[H3_SUBGRIDS["6_exact"]], sa30[H3_SUBGRIDS["6_exact"]], tags, kf),
            "NeDO_v2_Offline_6": v2_off.sample_minimax_h3(dit, refined, zv0, za0, num_steps=6, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=False),
            "NeDO_v2_DAgger_6": v2_dag.sample_minimax_h3(dit, refined, zv0, za0, num_steps=6, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=False),
            "NeDO_v2_Full_6": v2_full.sample_minimax_h3(dit, refined, zv0, za0, num_steps=6, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=True),
            "NeDO_v2_Full_6_s12": v2_full.sample_minimax_h3(dit, refined, zv0, za0, num_steps=6, sigmas_v=sv30[H3_SUBGRIDS["6_exact"]], sigmas_a=sa30[H3_SUBGRIDS["6_exact"]], use_learned_sigmas=False, token_tags=tags, kf_latent=kf, apply_inner_refiner=True),
            "Euler_4": _run_euler(dit, refined, zv0, za0, sv30[H3_SUBGRIDS["4_exact"]], sa30[H3_SUBGRIDS["4_exact"]], tags, kf),
            "NeDO_v2_Offline_4": v2_off.sample_minimax_h3(dit, refined, zv0, za0, num_steps=4, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=False),
            "NeDO_v2_DAgger_4": v2_dag.sample_minimax_h3(dit, refined, zv0, za0, num_steps=4, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=False),
            "NeDO_v2_Full_4": v2_full.sample_minimax_h3(dit, refined, zv0, za0, num_steps=4, use_learned_sigmas=True, token_tags=tags, kf_latent=kf, apply_inner_refiner=True),
        }

    methods = [
        "Euler_30_ref", "Euler_8", "NeDO_v1_Sharp_8", "NeDO_v2_Offline_8", "NeDO_v2_DAgger_8", "NeDO_v2_Full_8", "NeDO_v2_Full_8_s12",
        "Euler_6", "NeDO_v1_Sharp_6", "NeDO_v2_Offline_6", "NeDO_v2_DAgger_6", "NeDO_v2_Full_6", "NeDO_v2_Full_6_s12",
        "Euler_4", "NeDO_v2_Offline_4", "NeDO_v2_DAgger_4", "NeDO_v2_Full_4",
    ]

    # A. 6 Unseen I2V @ 384x640 (17f)
    lat_i2v_384, stat_i2v_384 = {}, {}
    for si, (seq, _) in enumerate(TEST_CASES):
        refined = dit.refine_text(test_vl[seq]["embeds"].to(device))
        tags = test_vl[seq]["token_tags"]
        kf = kf_384[seq].to(device)
        zv0 = torch.randn((1, 24, 5, 24, 40), generator=torch.Generator(device=device).manual_seed(9100 + si), device=device)
        za0 = torch.randn((1, 32, 2, 28), generator=torch.Generator(device=device).manual_seed(9200 + si), device=device)
        runs = _run_suite(refined, zv0, za0, tags, kf)
        zv_ref, za_ref = runs["Euler_30_ref"]["z_v"], runs["Euler_30_ref"]["z_a"]
        lat_i2v_384[seq], stat_i2v_384[seq] = {}, {}
        for m in methods:
            r = runs[m]
            lat_i2v_384[seq][m] = r["z_v"].cpu()
            stat_i2v_384[seq][m] = dict(
                dit_sec=r["dit_sec"], solver_ms=r["solver_ms"], refiner_ms=r["refiner_ms"],
                v_rmse=0.0 if m == "Euler_30_ref" else float(torch.sqrt(F.mse_loss(r["z_v"], zv_ref) + 1e-12).item()),
                a_rmse=0.0 if m == "Euler_30_ref" else float(torch.sqrt(F.mse_loss(r["z_a"], za_ref) + 1e-12).item()),
            )
        print(
            f"  I2V-384p '{seq:14s}' | Eu8={stat_i2v_384[seq]['Euler_8']['v_rmse']:.4f} v1_8={stat_i2v_384[seq]['NeDO_v1_Sharp_8']['v_rmse']:.4f} "
            f"v2D_8={stat_i2v_384[seq]['NeDO_v2_DAgger_8']['v_rmse']:.4f} | Eu6={stat_i2v_384[seq]['Euler_6']['v_rmse']:.4f} "
            f"v2D_6={stat_i2v_384[seq]['NeDO_v2_DAgger_6']['v_rmse']:.4f} | Eu4={stat_i2v_384[seq]['Euler_4']['v_rmse']:.4f} "
            f"v2D_4={stat_i2v_384[seq]['NeDO_v2_DAgger_4']['v_rmse']:.4f}",
            flush=True,
        )

    # B. Zero-Shot High-Res 512x896 (22f, 7 lat frames) on 3 flagship unseen I2V scenes!
    lat_i2v_512, stat_i2v_512 = {}, {}
    for si, seq in enumerate(hi_seqs):
        refined = dit.refine_text(test_vl[seq]["embeds"].to(device))
        tags = test_vl[seq]["token_tags"]
        kf = kf_512[seq].to(device)
        zv0 = torch.randn((1, 24, 7, 32, 56), generator=torch.Generator(device=device).manual_seed(9500 + si), device=device)
        za0 = torch.randn((1, 32, 2, 37), generator=torch.Generator(device=device).manual_seed(9600 + si), device=device)
        runs = _run_suite(refined, zv0, za0, tags, kf)
        zv_ref, za_ref = runs["Euler_30_ref"]["z_v"], runs["Euler_30_ref"]["z_a"]
        lat_i2v_512[seq], stat_i2v_512[seq] = {}, {}
        for m in methods:
            r = runs[m]
            lat_i2v_512[seq][m] = r["z_v"].cpu()
            stat_i2v_512[seq][m] = dict(
                dit_sec=r["dit_sec"], solver_ms=r["solver_ms"], refiner_ms=r["refiner_ms"],
                v_rmse=0.0 if m == "Euler_30_ref" else float(torch.sqrt(F.mse_loss(r["z_v"], zv_ref) + 1e-12).item()),
                a_rmse=0.0 if m == "Euler_30_ref" else float(torch.sqrt(F.mse_loss(r["z_a"], za_ref) + 1e-12).item()),
            )
        print(
            f"  I2V-512p '{seq:14s}' | Eu8={stat_i2v_512[seq]['Euler_8']['v_rmse']:.4f} v1_8={stat_i2v_512[seq]['NeDO_v1_Sharp_8']['v_rmse']:.4f} "
            f"v2D_8={stat_i2v_512[seq]['NeDO_v2_DAgger_8']['v_rmse']:.4f} | Eu6={stat_i2v_512[seq]['Euler_6']['v_rmse']:.4f} "
            f"v2D_6={stat_i2v_512[seq]['NeDO_v2_DAgger_6']['v_rmse']:.4f} | Eu4={stat_i2v_512[seq]['Euler_4']['v_rmse']:.4f} "
            f"v2D_4={stat_i2v_512[seq]['NeDO_v2_DAgger_4']['v_rmse']:.4f}",
            flush=True,
        )

    # C. 6 Unseen T2VA Prompts @ 384x640 (17f)
    lat_t2v_384, stat_t2v_384 = {}, {}
    for pi, pr in enumerate(TEST_PROMPTS):
        key = f"t2va_{pi}"
        refined = dit.refine_text(t2va_embeds[pr].to(device))
        zv0 = torch.randn((1, 24, 5, 24, 40), generator=torch.Generator(device=device).manual_seed(9800 + pi), device=device)
        za0 = torch.randn((1, 32, 2, 28), generator=torch.Generator(device=device).manual_seed(9900 + pi), device=device)
        runs = _run_suite(refined, zv0, za0, None, None)
        zv_ref, za_ref = runs["Euler_30_ref"]["z_v"], runs["Euler_30_ref"]["z_a"]
        lat_t2v_384[key], stat_t2v_384[key] = {}, {}
        for m in methods:
            r = runs[m]
            lat_t2v_384[key][m] = r["z_v"].cpu()
            stat_t2v_384[key][m] = dict(
                dit_sec=r["dit_sec"], solver_ms=r["solver_ms"], refiner_ms=r["refiner_ms"],
                v_rmse=0.0 if m == "Euler_30_ref" else float(torch.sqrt(F.mse_loss(r["z_v"], zv_ref) + 1e-12).item()),
                a_rmse=0.0 if m == "Euler_30_ref" else float(torch.sqrt(F.mse_loss(r["z_a"], za_ref) + 1e-12).item()),
            )

    # Free 21 GB DiT -> Decode all videos with FP16 Video VAE & compute pixel metrics + save visual strips!
    del dit, v1_sharp, v2_off, v2_dag
    sv8, sa8 = v2_full.get_learned_sigmas(8)
    sv6, sa6 = v2_full.get_learned_sigmas(6)
    sv4, sa4 = v2_full.get_learned_sigmas(4)
    learned_sigmas = {
        "8_v": [float(x) for x in sv8.detach().cpu()], "8_a": [float(x) for x in sa8.detach().cpu()],
        "6_v": [float(x) for x in sv6.detach().cpu()], "6_a": [float(x) for x in sa6.detach().cpu()],
        "4_v": [float(x) for x in sv4.detach().cpu()], "4_a": [float(x) for x in sa4.detach().cpu()],
    }
    param_counts = v2_full.count_parameters()
    del v2_full
    gc.collect()
    torch.cuda.empty_cache()

    vae.to(device=device, dtype=torch.float16)

    def _decode_and_summarize(lat_dict: dict, stat_dict: dict, save_prefix: str | None = None, save_seqs: tuple[str, ...] = ()) -> dict:
        agg = {m: {k: [] for k in ("dit_sec", "solver_ms", "refiner_ms", "v_rmse", "a_rmse", "psnr", "ssim", "sharp", "sharp_late", "temp")} for m in methods}
        for key in lat_dict:
            ref_f = decode_minimax_h3_video(vae, lat_dict[key]["Euler_30_ref"], l_mean, l_std)
            vids_u8, vids_f = {}, {}
            for m in methods:
                vf = ref_f if m == "Euler_30_ref" else decode_minimax_h3_video(vae, lat_dict[key][m], l_mean, l_std)
                psnr = 99.0 if m == "Euler_30_ref" else float(-10.0 * np.log10(max(float(F.mse_loss(vf, ref_f).item()), 1e-10)))
                ssim = 1.0 if m == "Euler_30_ref" else float(compute_ssim_video(vf, ref_f))
                sharp = float(compute_sharpness(vf))
                t_mid = max(1, vf.shape[2] // 2)
                sharp_late = float(compute_sharpness(vf[:, :, t_mid:]))
                temp = float(compute_temporal_l1(vf))
                st = stat_dict[key][m]
                for k_name, val in [
                    ("dit_sec", st["dit_sec"]), ("solver_ms", st["solver_ms"]), ("refiner_ms", st["refiner_ms"]),
                    ("v_rmse", st["v_rmse"]), ("a_rmse", st["a_rmse"]),
                    ("psnr", psnr), ("ssim", ssim), ("sharp", sharp), ("sharp_late", sharp_late), ("temp", temp),
                ]:
                    agg[m][k_name].append(val)
                if save_prefix and key in save_seqs:
                    vids_f[m] = vf
                    vids_u8[m] = (vf[0].permute(1, 2, 3, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

            if save_prefix and key in save_seqs:
                f_zoom = min(10, vids_u8["Euler_30_ref"].shape[0] - 1)
                save_video_comparison_strip(
                    {
                        f"Euler 30st Ref ({stat_dict[key]['Euler_30_ref']['dit_sec']:.2f}s)": vids_u8["Euler_30_ref"],
                        f"Euler 6st ({stat_dict[key]['Euler_6']['dit_sec']:.2f}s, vRMSE={stat_dict[key]['Euler_6']['v_rmse']:.3f})": vids_u8["Euler_6"],
                        f"NeDO v1 Sharp 6st (vRMSE={stat_dict[key]['NeDO_v1_Sharp_6']['v_rmse']:.3f})": vids_u8["NeDO_v1_Sharp_6"],
                        f"NeDO v2 DAgger 6st (vRMSE={stat_dict[key]['NeDO_v2_DAgger_6']['v_rmse']:.3f})": vids_u8["NeDO_v2_DAgger_6"],
                        f"NeDO v2 FULL 6st (vRMSE={stat_dict[key]['NeDO_v2_Full_6']['v_rmse']:.3f})": vids_u8["NeDO_v2_Full_6"],
                        f"NeDO v2 FULL 4st ({stat_dict[key]['NeDO_v2_Full_4']['dit_sec']:.2f}s, 7.5x, vRMSE={stat_dict[key]['NeDO_v2_Full_4']['v_rmse']:.3f})": vids_u8["NeDO_v2_Full_4"],
                    },
                    str(OUT_DIR / f"{save_prefix}_{key}.png"),
                    num_frames=5,
                    title=f"MiniMax-H3 NeDO-Solver v2 (9.4M) vs. v1 vs. Euler — Unseen '{key}'",
                )
                _save_zoom_detail_strip(
                    {
                        "Teacher Euler 30st": vids_u8["Euler_30_ref"],
                        "Euler 6st": vids_u8["Euler_6"],
                        "NeDO v1 Sharp 6st": vids_u8["NeDO_v1_Sharp_6"],
                        "NeDO v2 DAgger 6st": vids_u8["NeDO_v2_DAgger_6"],
                        "NeDO v2 FULL 6st": vids_u8["NeDO_v2_Full_6"],
                    },
                    OUT_DIR / f"{save_prefix}_sharp_zoom_{key}.png",
                    frame_idx=f_zoom,
                    title=f"2.4x Detail Zoom — MiniMax-H3 v2 vs v1 vs Euler — Unseen '{key}'",
                )
                save_side_by_side_gif(
                    [
                        ("Euler 30st Ref", vids_f["Euler_30_ref"]),
                        ("Euler 6st (5.0x)", vids_f["Euler_6"]),
                        ("NeDO v1 Sharp 6st", vids_f["NeDO_v1_Sharp_6"]),
                        ("NeDO v2 FULL 6st", vids_f["NeDO_v2_Full_6"]),
                    ],
                    OUT_DIR / f"{save_prefix}_{key}.gif",
                    fps=8,
                )

        ref_dit = float(np.mean(agg["Euler_30_ref"]["dit_sec"]))
        summary = {}
        for m in methods:
            dm = float(np.mean(agg[m]["dit_sec"]))
            summary[m] = {
                "dit_sec": dm,
                "solver_ms": float(np.mean(agg[m]["solver_ms"])),
                "refiner_ms": float(np.mean(agg[m]["refiner_ms"])),
                "speedup": ref_dit / max(dm, 1e-6),
                "v_rmse": float(np.mean(agg[m]["v_rmse"])),
                "a_rmse": float(np.mean(agg[m]["a_rmse"])),
                "psnr": float(np.mean(agg[m]["psnr"])),
                "ssim": float(np.mean(agg[m]["ssim"])),
                "sharp": float(np.mean(agg[m]["sharp"])),
                "sharp_late": float(np.mean(agg[m]["sharp_late"])),
                "temp": float(np.mean(agg[m]["temp"])),
            }
        return summary

    sum_i2v_384 = _decode_and_summarize(lat_i2v_384, stat_i2v_384, save_prefix="minimax_h3_i2v_v2_384p", save_seqs=("dog", "bmx-trees", "surf"))
    sum_i2v_512 = _decode_and_summarize(lat_i2v_512, stat_i2v_512, save_prefix="minimax_h3_i2v_v2_512p", save_seqs=hi_seqs)
    sum_t2v_384 = _decode_and_summarize(lat_t2v_384, stat_t2v_384, save_prefix="minimax_h3_v2_t2va_384p", save_seqs=("t2va_0", "t2va_1"))

    payload = {
        "backbone": "MiniMax-H3 FL2VA Pruned INT8 ConvRot (33B Omni Video+Audio, 1 NFE/step)",
        "solver": "NeDOOmniODESolverV2 (9.41M Regime-Split + 1-bit is_i2v + h_his=3 + Coupled Learned Sigmas + 2-Round DAgger + VGG-16 InnerRefiner)",
        "param_counts": param_counts,
        "learned_sigmas": learned_sigmas,
        "summary_i2v_384p_6unseen": sum_i2v_384,
        "summary_i2v_512p_3unseen": sum_i2v_512,
        "summary_t2va_384p_6unseen": sum_t2v_384,
    }
    EVAL_V2_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n=== SAVED FULL EVAL TO {EVAL_V2_JSON} ===", flush=True)
    for title, sm in [
        ("I2V 384p (6 Unseen DAVIS)", sum_i2v_384),
        ("I2V 512p Zero-Shot (3 Unseen DAVIS)", sum_i2v_512),
        ("T2VA 384p (6 Unseen Prompts)", sum_t2v_384),
    ]:
        print(f"\n--- {title} ---", flush=True)
        for m in methods:
            s = sm[m]
            print(
                f"  {m:18s} | {s['dit_sec']:5.2f}s ({s['speedup']:4.1f}x) | sol={s['solver_ms']:4.1f}ms ref={s['refiner_ms']:3.1f}ms | "
                f"vRMSE={s['v_rmse']:.4f} aRMSE={s['a_rmse']:.4f} | PSNR={s['psnr']:5.2f} SSIM={s['ssim']:.4f} | sharp={s['sharp']:5.1f}/{s['sharp_late']:5.1f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["collect", "train_offline", "dagger", "sharpen", "eval", "all"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.stage in ("collect", "all"):
        stage_collect(num_train=48)
    if args.stage in ("train_offline", "all"):
        stage_train_offline(steps=2400)
    if args.stage in ("dagger", "all"):
        stage_dagger(rounds=2, ft_steps_per_round=650)
    if args.stage in ("sharpen", "all"):
        stage_sharpen(steps=240)
    if args.stage in ("eval", "all"):
        stage_eval()
    print(f"\nPipeline stage '{args.stage}' finished in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
