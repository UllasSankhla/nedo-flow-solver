"""End-to-End NeDO-Solver Pipeline on MiniMax-H3 FL2VA Pruned INT8 ConvRot.

1. Encodes 20 train + 4 val + 6 UNSEEN test prompts once via Qwen3-VL-32B INT8 ConvRot.
2. Collects 24 exact 30-step MiniMax-H3 INT8 ConvRot teacher trajectories (24-ch video + 32-ch stereo audio).
3. Trains our unified 492K-param NeDOOmniODESolver (Video 24-ch + Audio 32-ch, velocity_sign=+1.0,
   CFG-distilled 1-NFE) across 10/8/6/4-step subgrids (~90s offline, 0 DiT backprop!).
4. Benchmarks ALL 6 UNSEEN test prompts (384x640, 17f) AND zero-shot higher-res 512x896 (25f),
   evaluating BOTH video (RMSE, PSNR, SSIM, Sharpness) & stereo audio (aud_RMSE), and saves
   results JSON + readable horizontal-header strips + 2x2 GIFs directly to /mnt/disk2/deflow/outputs/.
"""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nedo_diff.minimax_h3_engine import (
    decode_minimax_h3_video,
    encode_prompts_qwen3vl_int8,
    load_minimax_h3_dit,
    load_minimax_h3_video_vae,
)
from nedo_diff.ode_solver import NeDOOmniODESolver, make_minimax_h3_sigmas
from nedo_diff.video_viz import save_video_comparison_strip, video_tensor_to_uint8
from scripts.collect_wan_trajectories import TEST_PROMPTS, TRAIN_PROMPTS, VAL_PROMPTS
from scripts.eval_nedo_solver import compute_sharpness, compute_ssim_video, compute_temporal_l1, save_side_by_side_gif


# Exact subgrids of 30-step MiniMax-H3 teacher (indices 0..30)
H3_SUBGRIDS = {
    "10st": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
    "8st":  [0, 4, 8, 12, 15, 19, 23, 27, 30],
    "6st":  [0, 5, 10, 15, 20, 25, 30],
    "4st":  [0, 8, 15, 23, 30],
}


def sample_random_grid(num_steps: int, total: int = 30) -> list[int]:
    u = torch.sort(torch.rand(num_steps - 1)).values
    pts = (u * (total - 1)).round().long().tolist()
    grid = [0]
    for x in pts:
        x = max(grid[-1] + 1, min(total - (num_steps - len(grid)), int(x)))
        grid.append(x)
    grid.append(total)
    return grid


def grad_detail_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1])
    dy = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    dt = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    return dx + dy + dt


def compute_omni_batch_loss(
    omni: NeDOOmniODESolver,
    clips: list[dict],
    grid: list[int],
    device: str,
    hflip: bool = False,
    noise_std: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    B = len(clips)
    N = len(grid) - 1
    sv_full = clips[0]["sv"].to(device=device, dtype=torch.float32)
    sa_full = clips[0]["sa"].to(device=device, dtype=torch.float32)

    zv = torch.stack([c["zv_traj"][grid] for c in clips], dim=1).to(device=device, dtype=torch.float32)  # [N+1, B, 24, T, H, W]
    vv = torch.stack([c["vv_traj"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    # Audio: [N+1, B, 32, 2, T_a] -> flatten stereo channels into batch [N+1, B*2, 32, T_a] for 1D solver
    za = torch.stack([c["za_traj"][grid] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    va = torch.stack([c["va_traj"][grid[:-1]] for c in clips], dim=1).to(device=device, dtype=torch.float32)
    za = za.permute(0, 1, 3, 2, 4).reshape(N + 1, B * 2, 32, -1)
    va = va.permute(0, 1, 3, 2, 4).reshape(N, B * 2, 32, -1)

    if hflip:
        zv = zv.flip(-1)
        vv = vv.flip(-1)

    # Video rollout state
    vp1 = vp2 = ve_p = hp_v = sc_v = None
    # Audio rollout state
    ap1 = ap2 = ae_p = hp_a = sc_a = None

    zv_cum = zv[0]
    za_cum = za[0]
    lv_step = torch.tensor(0.0, device=device)
    la_step = torch.tensor(0.0, device=device)
    lv_grad = torch.tensor(0.0, device=device)

    for k in range(N):
        sv0 = sv_full[grid[k]].expand(B)
        sv1 = sv_full[grid[k + 1]].expand(B)
        hv = (sv0 - sv1).clamp(min=1e-5)

        sa0 = sa_full[grid[k]].expand(B * 2)
        sa1 = sa_full[grid[k + 1]].expand(B * 2)
        ha = (sa0 - sa1).clamp(min=1e-5)

        zv_in = zv[k]
        if noise_std > 0.0 and k > 0:
            zv_in = zv_in + noise_std * float(hv[0].item()) * torch.randn_like(zv_in)

        zv_nxt, v_eff, sc_v = omni.video_solver.step_velocity(
            z_t=zv_in, v_cond=vv[k], v_uncond=vv[k], sigma=sv0, sigma_next=sv1,
            guidance_scale=1.0, v_prev1=vp1, v_prev2=vp2, v_eff_prev=ve_p, h_prev=hp_v, scale_prev=sc_v,
        )
        za_nxt, a_eff, sc_a = omni.audio_solver.step_velocity(
            z_t=za[k], v_pred=va[k], sigma=sa0, sigma_next=sa1,
            sigma_vid=sv_full[grid[k]].expand(B * 2), h_vid=hv[0].expand(B * 2),
            v_prev1=ap1, v_prev2=ap2, v_eff_prev=ae_p, h_prev=hp_a, scale_prev=sc_a,
        )

        wv = 1.0 / (hv[0].item() + 0.04)
        wa = 1.0 / (ha[0].item() + 0.04)
        lv_step = lv_step + wv * F.mse_loss(zv_nxt, zv[k + 1])
        la_step = la_step + wa * F.mse_loss(za_nxt, za[k + 1])

        zv_cum = zv_cum + hv.view(B, 1, 1, 1, 1) * v_eff
        za_cum = za_cum + ha.view(B * 2, 1, 1) * a_eff

        if k == N - 1:
            lv_grad = grad_detail_loss(zv_nxt, zv[N]) + grad_detail_loss(zv_cum, zv[N])

        vp2, vp1, ve_p, hp_v = vp1, vv[k], v_eff, hv
        ap2, ap1, ae_p, hp_a = ap1, va[k], a_eff, ha

    lv_end = F.mse_loss(zv_cum, zv[N])
    la_end = F.mse_loss(za_cum, za[N])
    loss = (lv_step / N + 0.65 * lv_end + 0.12 * lv_grad) + 0.4 * (la_step / N + 0.65 * la_end)
    return loss, {
        "loss": float(loss.item()),
        "v_rmse": float(torch.sqrt(lv_end.detach() + 1e-12).item()),
        "a_rmse": float(torch.sqrt(la_end.detach() + 1e-12).item()),
    }


@torch.no_grad()
def rollout_h3_euler(dit, ref_txt, zv0, za0, sv, sa):
    zv, za = zv0.clone(), za0.clone()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(len(sv) - 1):
        vv, va = dit.forward_t2va(zv, za, ref_txt, float(sv[k]), float(sa[k]))
        zv = zv + float(sv[k] - sv[k + 1]) * vv
        za = za + float(sa[k] - sa[k + 1]) * va
    torch.cuda.synchronize()
    return zv, za, time.perf_counter() - t0


@torch.no_grad()
def rollout_h3_nedo(dit, omni: NeDOOmniODESolver, ref_txt, zv0, za0, sv, sa):
    device = zv0.device
    zv = zv0.clone()
    # Audio flattened [2, 32, T_a] for stereo 1D solver
    za_flat = za0[0].permute(1, 0, 2).contiguous()  # [2, 32, T_a]

    vp1 = vp2 = ve_p = hp_v = sc_v = None
    ap1 = ap2 = ae_p = hp_a = sc_a = None

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(len(sv) - 1):
        za_in = za_flat.permute(1, 0, 2).unsqueeze(0).contiguous()  # [1, 32, 2, T_a]
        vv, va = dit.forward_t2va(zv, za_in, ref_txt, float(sv[k]), float(sa[k]))
        va_flat = va[0].permute(1, 0, 2).contiguous()

        sv0 = torch.tensor([float(sv[k])], device=device)
        sv1 = torch.tensor([float(sv[k + 1])], device=device)
        sa0 = torch.tensor([float(sa[k]), float(sa[k])], device=device)
        sa1 = torch.tensor([float(sa[k + 1]), float(sa[k + 1])], device=device)
        hv = (sv0 - sv1).clamp(min=1e-5)
        ha = (sa0 - sa1).clamp(min=1e-5)

        zv, v_eff, sc_v = omni.video_solver.step_velocity(
            z_t=zv, v_cond=vv, v_uncond=vv, sigma=sv0, sigma_next=sv1,
            guidance_scale=1.0, v_prev1=vp1, v_prev2=vp2, v_eff_prev=ve_p, h_prev=hp_v, scale_prev=sc_v,
        )
        za_flat, a_eff, sc_a = omni.audio_solver.step_velocity(
            z_t=za_flat, v_pred=va_flat, sigma=sa0, sigma_next=sa1,
            sigma_vid=sv0.expand(2), h_vid=hv.expand(2),
            v_prev1=ap1, v_prev2=ap2, v_eff_prev=ae_p, h_prev=hp_a, scale_prev=sc_a,
        )
        vp2, vp1, ve_p, hp_v = vp1, vv, v_eff, hv
        ap2, ap1, ae_p, hp_a = ap1, va_flat, a_eff, ha

    za_out = za_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
    torch.cuda.synchronize()
    return zv, za_out, time.perf_counter() - t0


def main():
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda:0"

    traj_dir = Path("/mnt/disk2/deflow/data/minimax_h3_trajs")
    traj_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/mnt/disk2/deflow/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_prompts = TRAIN_PROMPTS[:20]
    val_prompts = VAL_PROMPTS
    test_prompts = TEST_PROMPTS
    all_prompts = train_prompts + val_prompts + test_prompts

    # ==================== STEP 1: ENCODE ALL 30 PROMPTS ONCE ====================
    emb_path = traj_dir / "prompt_embeds.pt"
    if emb_path.exists():
        print(f"Loading cached Qwen3-VL-32B INT8 ConvRot embeddings from {emb_path}", flush=True)
        prompt_embeds = torch.load(emb_path, map_location="cpu", weights_only=False)
    else:
        prompt_embeds = encode_prompts_qwen3vl_int8(all_prompts, device=device)
        torch.save(prompt_embeds, emb_path)

    # ==================== STEP 2: COLLECT 24 TEACHER TRAJECTORIES ====================
    dit = load_minimax_h3_dit(device)
    sv30, _ = make_minimax_h3_sigmas(31, shift=12.0)
    sa30, _ = make_minimax_h3_sigmas(31, shift=3.0)

    specs = (
        [("train", i, p, 8000 + i) for i, p in enumerate(train_prompts)]
        + [("val", i, p, 9000 + i) for i, p in enumerate(val_prompts)]
    )

    t_c0 = time.perf_counter()
    for idx_all, (split, i, prompt, seed) in enumerate(specs):
        fpath = traj_dir / f"{split}_{i:02d}.pt"
        if fpath.exists():
            continue
        ref_txt = dit.refine_text(prompt_embeds[prompt].to(device))
        gen = torch.Generator(device=device).manual_seed(seed)
        zv = torch.randn((1, 24, 5, 24, 40), generator=gen, device=device, dtype=torch.float32)
        za = torch.randn((1, 32, 2, 28), generator=gen, device=device, dtype=torch.float32)

        zv_traj = torch.empty((31, 24, 5, 24, 40), dtype=torch.float16)
        vv_traj = torch.empty((30, 24, 5, 24, 40), dtype=torch.float16)
        za_traj = torch.empty((31, 32, 2, 28), dtype=torch.float16)
        va_traj = torch.empty((30, 32, 2, 28), dtype=torch.float16)

        zv_traj[0] = zv[0].cpu().to(torch.float16)
        za_traj[0] = za[0].cpu().to(torch.float16)

        torch.cuda.synchronize()
        ts = time.perf_counter()
        for k in range(30):
            vv, va = dit.forward_t2va(zv, za, ref_txt, float(sv30[k]), float(sa30[k]))
            vv_traj[k] = vv[0].cpu().to(torch.float16)
            va_traj[k] = va[0].cpu().to(torch.float16)
            zv = zv + float(sv30[k] - sv30[k + 1]) * vv
            za = za + float(sa30[k] - sa30[k + 1]) * va
            zv_traj[k + 1] = zv[0].cpu().to(torch.float16)
            za_traj[k + 1] = za[0].cpu().to(torch.float16)
        torch.cuda.synchronize()
        torch.save({"split": split, "idx": i, "seed": seed, "prompt": prompt, "sv": sv30, "sa": sa30,
                    "zv_traj": zv_traj, "vv_traj": vv_traj, "za_traj": za_traj, "va_traj": va_traj}, fpath)
        print(f"[{idx_all+1:02d}/24] Saved {fpath.name} | {time.perf_counter()-ts:.2f}s | zv0_std={zv_traj[-1].float().std().item():.3f}", flush=True)
    print(f"Teacher collection phase done in {time.perf_counter()-t_c0:.1f}s!", flush=True)

    # Free DiT temporarily during training so GPU has 31 GB free, or keep? 21 GB DiT + 1 GB solver fits!
    # Freeing makes training 100% OOM-proof and takes only 4s to reload later.
    del dit
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== STEP 3: TRAIN UNIFIED NeDOOmniODESolver ====================
    train_clips = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(traj_dir.glob("train_*.pt"))]
    val_clips = [torch.load(p, map_location="cpu", weights_only=False) for p in sorted(traj_dir.glob("val_*.pt"))]

    omni_kwargs = {
        "video_channels": 24,
        "audio_channels": 32,
        "video_hidden": 48,
        "video_mid": 64,
        "audio_hidden": 48,
        "audio_mid": 64,
        "velocity_sign": 1.0,
        "use_cfg_decomp": False,
    }
    omni = NeDOOmniODESolver(**omni_kwargs).to(device)
    print(f"\nTraining NeDOOmniODESolver ({omni.count_parameters():,} params) for MiniMax-H3 INT8 ConvRot...", flush=True)

    scale_params = [p for n, p in omni.named_parameters() if "scale_head" in n]
    other_params = [p for n, p in omni.named_parameters() if "scale_head" not in n]
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": 1.5e-3}, {"params": scale_params, "lr": 3.75e-4}],
        weight_decay=1e-4,
    )
    total_steps = 1200
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=7.5e-5)

    def eval_val():
        omni.eval()
        out = {}
        with torch.no_grad():
            for gn in ["10st", "8st", "6st", "4st"]:
                _, st = compute_omni_batch_loss(omni, val_clips, H3_SUBGRIDS[gn], device)
                out[gn] = (st["v_rmse"], st["a_rmse"])
        omni.train()
        return out

    print(f"[Step 0000 - Euler init] Val (v_rmse, a_rmse): {eval_val()}", flush=True)
    t_tr0 = time.perf_counter()
    best_score, best_state = 1e9, None

    for step in range(1, total_steps + 1):
        omni.train()
        batch = random.sample(train_clips, k=4)
        r = random.random()
        if r < 0.30:
            grid = H3_SUBGRIDS["10st"]
        elif r < 0.60:
            grid = H3_SUBGRIDS["8st"]
        elif r < 0.80:
            grid = H3_SUBGRIDS["6st"]
        elif r < 0.90:
            grid = H3_SUBGRIDS["4st"]
        else:
            grid = sample_random_grid(random.choice([5, 6, 7, 8, 9, 10]))

        opt.zero_grad()
        loss, st = compute_omni_batch_loss(
            omni, batch, grid, device,
            hflip=(random.random() < 0.5),
            noise_std=(0.06 if step > 200 and random.random() < 0.5 else 0.0),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(omni.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == total_steps:
            vr = eval_val()
            sc = 0.35 * vr["8st"][0] + 0.35 * vr["6st"][0] + 0.20 * vr["10st"][0] + 0.10 * vr["4st"][0]
            if sc < best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in omni.state_dict().items()}
            print(
                f"[Step {step:04d}/{total_steps}] loss={st['loss']:.4f} | "
                f"val v_rmse: 10st={vr['10st'][0]:.4f} 8st={vr['8st'][0]:.4f} 6st={vr['6st'][0]:.4f} 4st={vr['4st'][0]:.4f} | "
                f"a8={vr['8st'][1]:.4f} ({time.perf_counter()-t_tr0:.1f}s)",
                flush=True,
            )

    omni.load_state_dict(best_state)
    omni.eval()
    ckpt_path = out_dir / "nedo_solver_minimax_h3_ckpt.pt"
    torch.save({"model": omni.state_dict(), "model_kwargs": omni_kwargs}, ckpt_path)
    Path("/mnt/disk2/deflow/checkpoints/nedo_solver_minimax_h3_omni.pt").unlink(missing_ok=True)
    Path("/mnt/disk2/deflow/checkpoints/nedo_solver_minimax_h3_omni.pt").symlink_to(ckpt_path)
    print(f"Saved MiniMax-H3 NeDOOmniODESolver to {ckpt_path} ({time.perf_counter()-t_tr0:.1f}s)", flush=True)

    del train_clips, val_clips
    gc.collect()

    # ==================== STEP 4: BENCHMARK 6 UNSEEN TEST PROMPTS ====================
    print("\n=== BENCHMARKING MiniMax-H3 INT8 ConvRot ON 6 COMPLETELY UNSEEN PROMPTS (384x640, 17f) ===", flush=True)
    dit = load_minimax_h3_dit(device)

    methods = ["Euler_30st_ref", "Euler_8st", "NeDO_8st", "Euler_6st", "NeDO_6st", "Euler_4st", "NeDO_4st"]
    lat_bank = {m: [] for m in methods}
    agg = {m: {"sec": [], "rmse": [], "aud_rmse": [], "psnr": [], "ssim": [], "sharp": [], "temp": []} for m in methods}

    for p_idx, prompt in enumerate(test_prompts):
        seed = 9500 + p_idx
        ref_txt = dit.refine_text(prompt_embeds[prompt].to(device))
        gen = torch.Generator(device=device).manual_seed(seed)
        zv0 = torch.randn((1, 24, 5, 24, 40), generator=gen, device=device, dtype=torch.float32)
        za0 = torch.randn((1, 32, 2, 28), generator=gen, device=device, dtype=torch.float32)

        zv_ref, za_ref, t_ref = rollout_h3_euler(dit, ref_txt, zv0, za0, sv30, sa30)
        lat_bank["Euler_30st_ref"].append((zv_ref.cpu(), za_ref.cpu(), t_ref))

        for mname, gkey, use_nedo in [
            ("Euler_8st", "8st", False), ("NeDO_8st", "8st", True),
            ("Euler_6st", "6st", False), ("NeDO_6st", "6st", True),
            ("Euler_4st", "4st", False), ("NeDO_4st", "4st", True),
        ]:
            g = H3_SUBGRIDS[gkey]
            if use_nedo:
                zv_m, za_m, dt_m = rollout_h3_nedo(dit, omni, ref_txt, zv0, za0, sv30[g], sa30[g])
            else:
                zv_m, za_m, dt_m = rollout_h3_euler(dit, ref_txt, zv0, za0, sv30[g], sa30[g])
            lat_bank[mname].append((zv_m.cpu(), za_m.cpu(), dt_m))

    # Also run 1 ZERO-SHOT higher-res 512x896 (25f -> latent [1,24,7,32,56], audio [1,32,2,42]) unseen prompt!
    print("\nRunning ZERO-SHOT higher-res 512x896 (25f) MiniMax-H3 INT8 ConvRot unseen prompt...", flush=True)
    hr_prompt = test_prompts[0]  # Samoyed in snow (100% unseen!)
    ref_txt_hr = dit.refine_text(prompt_embeds[hr_prompt].to(device))
    gen_hr = torch.Generator(device=device).manual_seed(9900)
    zv0_hr = torch.randn((1, 24, 7, 32, 56), generator=gen_hr, device=device, dtype=torch.float32)
    za0_hr = torch.randn((1, 32, 2, 42), generator=gen_hr, device=device, dtype=torch.float32)
    hr_bank = {}
    hr_bank["Euler_30st_ref"] = rollout_h3_euler(dit, ref_txt_hr, zv0_hr, za0_hr, sv30, sa30)
    for mname, gkey, use_nedo in [
        ("Euler_8st", "8st", False), ("NeDO_8st", "8st", True),
        ("Euler_6st", "6st", False), ("NeDO_6st", "6st", True),
        ("Euler_4st", "4st", False), ("NeDO_4st", "4st", True),
    ]:
        g = H3_SUBGRIDS[gkey]
        zv_m, za_m, dt_m = rollout_h3_nedo(dit, omni, ref_txt_hr, zv0_hr, za0_hr, sv30[g], sa30[g]) if use_nedo else rollout_h3_euler(dit, ref_txt_hr, zv0_hr, za0_hr, sv30[g], sa30[g])
        hr_bank[mname] = (zv_m.cpu(), za_m.cpu(), dt_m)
    hr_bank["Euler_30st_ref"] = (hr_bank["Euler_30st_ref"][0].cpu(), hr_bank["Euler_30st_ref"][1].cpu(), hr_bank["Euler_30st_ref"][2])

    # Free 21 GB DiT -> load 5.2 GB FP16 Video VAE cleanly to decode & measure pixel metrics!
    del dit, ref_txt, ref_txt_hr, zv0, za0, zv0_hr, za0_hr
    gc.collect()
    torch.cuda.empty_cache()

    vae, lmean, lstd = load_minimax_h3_video_vae(device)

    for p_idx, prompt in enumerate(test_prompts):
        zv_ref, za_ref, t_ref = lat_bank["Euler_30st_ref"][p_idx]
        v_ref = decode_minimax_h3_video(vae, zv_ref, lmean, lstd)
        rmap = {}
        print(f"\n[Unseen Prompt {p_idx+1}/6] {prompt[:75]}...", flush=True)
        for m in methods:
            zv_m, za_m, dt_m = lat_bank[m][p_idx]
            v_m = v_ref if m == "Euler_30st_ref" else decode_minimax_h3_video(vae, zv_m, lmean, lstd)
            rmse = float(torch.sqrt(F.mse_loss(zv_m.float(), zv_ref.float())).item())
            armse = float(torch.sqrt(F.mse_loss(za_m.float(), za_ref.float())).item())
            mse_px = float(F.mse_loss(v_m, v_ref).item())
            psnr = 99.0 if mse_px < 1e-10 else float(-10.0 * np.log10(mse_px))
            ssim = compute_ssim_video(v_m, v_ref)
            sharp = compute_sharpness(v_m)
            temp = compute_temporal_l1(v_m)
            agg[m]["sec"].append(dt_m)
            agg[m]["rmse"].append(rmse)
            agg[m]["aud_rmse"].append(armse)
            agg[m]["psnr"].append(psnr)
            agg[m]["ssim"].append(ssim)
            agg[m]["sharp"].append(sharp)
            agg[m]["temp"].append(temp)
            rmap[m] = (v_m, dt_m, rmse, psnr)
            print(f"  {m:15s} | {dt_m:4.2f}s | v_RMSE={rmse:.4f} | a_RMSE={armse:.4f} | PSNR={psnr:5.2f} dB | SSIM={ssim:.4f}", flush=True)

        if p_idx in (0, 1):
            save_video_comparison_strip(
                {
                    f"MiniMax-H3 INT8 ConvRot 30st Euler ({rmap['Euler_30st_ref'][1]:.2f}s, Ref)": video_tensor_to_uint8(rmap["Euler_30st_ref"][0]),
                    f"MiniMax-H3 INT8 ConvRot 8st Euler ({rmap['Euler_8st'][1]:.2f}s, {rmap['Euler_8st'][3]:.1f}dB)": video_tensor_to_uint8(rmap["Euler_8st"][0]),
                    f"NeDO-Solver MiniMax-H3 8st ({rmap['NeDO_8st'][1]:.2f}s, {rmap['NeDO_8st'][3]:.1f}dB)": video_tensor_to_uint8(rmap["NeDO_8st"][0]),
                    f"MiniMax-H3 INT8 ConvRot 6st Euler ({rmap['Euler_6st'][1]:.2f}s, {rmap['Euler_6st'][3]:.1f}dB)": video_tensor_to_uint8(rmap["Euler_6st"][0]),
                    f"NeDO-Solver MiniMax-H3 6st ({rmap['NeDO_6st'][1]:.2f}s, {rmap['NeDO_6st'][3]:.1f}dB)": video_tensor_to_uint8(rmap["NeDO_6st"][0]),
                    f"NeDO-Solver MiniMax-H3 4st ({rmap['NeDO_4st'][1]:.2f}s, {rmap['NeDO_4st'][3]:.1f}dB)": video_tensor_to_uint8(rmap["NeDO_4st"][0]),
                },
                str(out_dir / f"minimax_h3_int8_unseen_test{p_idx+1}_strip.png"),
                title=f"UNSEEN MiniMax-H3 INT8 ConvRot Prompt {p_idx+1} (384x640, 17f): 30st Euler vs 8/6/4st NeDO-Solver",
            )
            save_side_by_side_gif(
                [
                    (f"H3 INT8 30st ({rmap['Euler_30st_ref'][1]:.2f}s)", rmap["Euler_30st_ref"][0]),
                    (f"H3 INT8 6st Euler ({rmap['Euler_6st'][1]:.2f}s)", rmap["Euler_6st"][0]),
                    (f"H3 INT8 6st NeDO ({rmap['NeDO_6st'][1]:.2f}s)", rmap["NeDO_6st"][0]),
                    (f"H3 INT8 4st NeDO ({rmap['NeDO_4st'][1]:.2f}s)", rmap["NeDO_4st"][0]),
                ],
                str(out_dir / f"minimax_h3_int8_unseen_test{p_idx+1}_2x2.gif"),
                fps=8,
            )

    # Decode zero-shot 512x896 (25f) unseen test!
    zv_hr_ref, za_hr_ref, t_hr_ref = hr_bank["Euler_30st_ref"]
    v_hr_ref = decode_minimax_h3_video(vae, zv_hr_ref, lmean, lstd)
    hr_strip = {f"MiniMax-H3 INT8 ConvRot 30st Euler ({t_hr_ref:.2f}s, Ref)": video_tensor_to_uint8(v_hr_ref)}
    print("\n=== ZERO-SHOT 512x896 (25f) UNSEEN SAMOYED TEST ===")
    for m in ["Euler_8st", "NeDO_8st", "Euler_6st", "NeDO_6st", "NeDO_4st"]:
        zm, am, dtm = hr_bank[m]
        vm = decode_minimax_h3_video(vae, zm, lmean, lstd)
        rmse = float(torch.sqrt(F.mse_loss(zm.float(), zv_hr_ref.float())).item())
        armse = float(torch.sqrt(F.mse_loss(am.float(), za_hr_ref.float())).item())
        psnr = float(-10.0 * np.log10(float(F.mse_loss(vm, v_hr_ref).item()) + 1e-10))
        ssim = compute_ssim_video(vm, v_hr_ref)
        print(f"  {m:15s} | {dtm:5.2f}s ({t_hr_ref/dtm:4.1f}x) | v_RMSE={rmse:.4f} | a_RMSE={armse:.4f} | PSNR={psnr:5.2f} dB | SSIM={ssim:.4f}", flush=True)
        hr_strip[f"{m} ({dtm:.2f}s, {t_hr_ref/dtm:.1f}x, {psnr:.1f}dB, RMSE {rmse:.2f})"] = video_tensor_to_uint8(vm)
    save_video_comparison_strip(
        hr_strip,
        str(out_dir / "minimax_h3_int8_zeroshot_512x896_strip.png"),
        title="ZERO-SHOT MiniMax-H3 INT8 ConvRot (512x896, 25f, Unseen Samoyed): 30st Euler vs 8/6/4st NeDO-Solver",
    )

    print("\n================ MiniMax-H3 INT8 ConvRot SUMMARY (6 UNSEEN PROMPTS, 384x640, 17f) ================")
    ref_sec = float(np.mean(agg["Euler_30st_ref"]["sec"]))
    summary = {}
    for m in methods:
        s = {k: float(np.mean(v)) for k, v in agg[m].items()}
        s["speedup"] = ref_sec / max(s["sec"], 1e-6)
        summary[m] = s
        print(
            f"{m:15s} | {s['sec']:4.2f}s ({s['speedup']:4.1f}x) | "
            f"v_RMSE={s['rmse']:.4f} | a_RMSE={s['aud_rmse']:.4f} | "
            f"PSNR={s['psnr']:5.2f} dB | SSIM={s['ssim']:.4f} | sharp={s['sharp']:6.1f}"
        )

    with open(out_dir / "nedo_solver_minimax_h3_eval.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved MiniMax-H3 JSON summary to {out_dir / 'nedo_solver_minimax_h3_eval.json'}")


if __name__ == "__main__":
    main()
