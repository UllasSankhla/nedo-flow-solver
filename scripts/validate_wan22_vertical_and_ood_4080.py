#!/usr/bin/env python3
"""Rigorous RTX 4080 Validation Suite for Wan2.2-I2V-A14B FP8:
  1. Claim #1 Validation: Controlled Landscape (16:9) vs. Zero-Shot Vertical (9:16) Transfer
     at identical pixel counts (640x352 vs 352x640, 17f) on strictly unseen DAVIS scenes.
  2. Studio Artifact Root-Cause Diagnosis: Reproducing 480x832 (9:16) x 65f with fit=pad vs fit=crop
     comparing Official UniPC 40st Teacher vs UniPC 8st vs NeDO v2 DAgger 8st vs NeDO v2 FULL 8st.
  3. Claim #4 Validation: 16-clip (v1) vs 48-clip (v2) scaling + OOD 1:1 square + non-DAVIS
     synthetic geometric/editorial domain transfer.
  4. Artifact-Sensitive Metrics: Min-Frame PSNR, Last-Half PSNR, VGG-16 Perceptual Distance,
     2D-FFT Horizontal/Vertical Banding Index, Sharpness Retention Ratio, Temporal Flicker,
     and NeDO internal stability telemetry (s_global, s_local, max|d_raw|).

Runs strictly on RTX 4080 (16 GB) using dynamic last-N transformer block CPU offload when
needed for high-res/long-clip (480x832 65f) runs, leaving RTX 5090 completely untouched.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
import torchvision.models as tv_models

sys.path.insert(0, "/mnt/disk2/deflow")

from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine
from nedo_diff.ode_solver import NeDOVideoODESolver, make_flow_sigmas
from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2


OUT_JSON = Path("/mnt/disk2/deflow/outputs/wan22_a14b_vertical_ood_validation.json")
OUT_DIR = Path("/mnt/disk2/deflow/outputs")
DAVIS_DIR = Path("/mnt/disk2/deflow/data/DAVIS/JPEGImages/480p")

V1_CKPT = "/mnt/disk2/deflow/outputs/nedo_solver_wan22_a14b_fp8_sharp_ckpt.pt"
V2_DAGGER_CKPT = "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_wan22_a14b_fp8_dagger.pt"
V2_SHARP_CKPT = "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_wan22_a14b_fp8_sharp.pt"


def fit_image(img: Image.Image, target_w: int, target_h: int, mode: str = "crop") -> Image.Image:
    """Resize image to (target_w, target_h) with 'crop' (center cover) or 'pad' (black letterbox)."""
    img = img.convert("RGB")
    sw, sh = img.size
    if mode == "crop":
        scale = max(target_w / sw, target_h / sh)
        nw, nh = int(round(sw * scale)), int(round(sh * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - target_w) // 2
        top = (nh - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))
    elif mode == "pad":
        scale = min(target_w / sw, target_h / sh)
        nw, nh = int(round(sw * scale)), int(round(sh * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
        return canvas
    else:
        return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def make_synthetic_editorial_image(w: int = 800, h: int = 800) -> Image.Image:
    """Create a crisp non-DAVIS synthetic 2D editorial/architectural geometric image (pure OOD domain)."""
    img = Image.new("RGB", (w, h), (236, 240, 245))
    d = ImageDraw.Draw(img)
    # Sky gradient + architectural facade grid + crisp geometric forms
    for y in range(h // 2):
        c = int(215 - 60 * (y / (h // 2)))
        d.line([(0, y), (w, y)], fill=(c - 20, c, min(255, c + 35)))
    # Crisp sunlit architectural towers
    d.rectangle([w * 0.10, h * 0.22, w * 0.42, h * 0.90], fill=(242, 238, 230), outline=(45, 52, 62), width=4)
    d.rectangle([w * 0.48, h * 0.14, w * 0.88, h * 0.90], fill=(54, 72, 96), outline=(25, 32, 42), width=4)
    # High-frequency window grids (super sensitive to horizontal banding / blur!)
    for row in range(10):
        y0 = int(h * (0.26 + row * 0.058))
        for col in range(4):
            x0 = int(w * (0.13 + col * 0.068))
            d.rectangle([x0, y0, x0 + int(w * 0.045), y0 + int(h * 0.036)], fill=(65, 95, 130))
    for row in range(12):
        y0 = int(h * (0.18 + row * 0.055))
        for col in range(5):
            x0 = int(w * (0.51 + col * 0.070))
            d.rectangle([x0, y0, x0 + int(w * 0.046), y0 + int(h * 0.032)], fill=(235, 195, 110))
    # Foreground bold graphic circle + diagonal stripes
    d.ellipse([w * 0.30, h * 0.56, w * 0.64, h * 0.88], fill=(220, 68, 55), outline=(250, 250, 250), width=6)
    for k in range(8):
        x = int(w * 0.05 + k * w * 0.12)
        d.line([(x, int(h * 0.90)), (x + 50, h)], fill=(30, 35, 45), width=5)
    return img


class DynamicBlockOffloadManager:
    """Offloads the last `n_offload` WanTransformer blocks to CPU to keep peak VRAM <= 14.5 GB on 16 GB RTX 4080."""

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self._handles: list = []
        self._offloaded_blocks: list[nn.Module] = []

    def attach(self, expert: nn.Module, n_offload: int) -> None:
        self.detach()
        if n_offload <= 0:
            return
        total = len(expert.blocks)
        start = max(0, total - n_offload)
        for idx in range(start, total):
            blk = expert.blocks[idx]
            blk.to("cpu")
            self._offloaded_blocks.append(blk)

            def _pre(mod, inp, dev=self.device):
                mod.to(dev)

            def _post(mod, inp, out):
                mod.to("cpu")

            self._handles.append(blk.register_forward_pre_hook(_pre))
            self._handles.append(blk.register_forward_hook(_post))
        torch.cuda.empty_cache()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._offloaded_blocks.clear()


def _safe_move_expert(eng: Wan22A14BFP8Engine, want: str, n_offload: int, mgr: DynamicBlockOffloadManager) -> float:
    """Move requested expert onto RTX 4080 with optional tail-block CPU offload."""
    ts = time.perf_counter()
    if eng._active_on_primary != want:
        mgr.detach()
        if eng._active_on_primary == "high" and eng.high_expert is not None:
            eng.high_expert.to("cpu")
        elif eng._active_on_primary == "low" and eng.low_expert is not None:
            eng.low_expert.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        target = eng.low_expert if want == "low" else eng.high_expert
        total = len(target.blocks)
        keep_gpu = max(0, total - n_offload)
        # Move non-block modules first
        for name, child in target.named_children():
            if name != "blocks":
                child.to(eng.primary_device)
        if hasattr(target, "scale_shift_table"):
            target._parameters["scale_shift_table"] = nn.Parameter(
                target.scale_shift_table.data.to(eng.primary_device), requires_grad=False
            )
        for idx in range(total):
            target.blocks[idx].to(eng.primary_device if idx < keep_gpu else "cpu")
        torch.cuda.synchronize(eng.primary_device)
        eng._active_on_primary = want
        mgr.attach(target, n_offload)
    else:
        # Ensure offload count matches current case
        target = eng.low_expert if want == "low" else eng.high_expert
        cur_off = len(mgr._offloaded_blocks)
        if cur_off != n_offload:
            mgr.detach()
            total = len(target.blocks)
            keep_gpu = max(0, total - n_offload)
            for idx in range(total):
                target.blocks[idx].to(eng.primary_device if idx < keep_gpu else "cpu")
            torch.cuda.empty_cache()
            mgr.attach(target, n_offload)
    return time.perf_counter() - ts


def make_offload_predict_cfg_pair(eng: Wan22A14BFP8Engine, n_offload: int, mgr: DynamicBlockOffloadManager):
    """Monkey-patchable predict_cfg_pair that respects tail-block CPU offload on 16 GB RTX 4080."""
    @torch.no_grad()
    def _predict(latent_36ch, timestep, prompt_embeds, neg_embeds, is_low_expert):
        want = "low" if is_low_expert else "high"
        swap_sec = _safe_move_expert(eng, want, n_offload, mgr)
        expert = eng.low_expert if is_low_expert else eng.high_expert
        dev = eng.primary_device
        x_in = latent_36ch.to(device=dev, dtype=eng.compute_dtype)
        t_in = timestep.to(device=dev)
        pe = prompt_embeds.to(device=dev, dtype=eng.compute_dtype)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe, return_dict=False)[0].float()
        if neg_embeds is not None:
            ne = neg_embeds.to(device=dev, dtype=eng.compute_dtype)
            vu = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=ne, return_dict=False)[0].float()
        else:
            vu = vc
        torch.cuda.synchronize(dev)
        dit_sec = time.perf_counter() - t0
        return vc, vu, dit_sec, swap_sec
    return _predict


def park_all_experts_cpu(eng: Wan22A14BFP8Engine, mgr: DynamicBlockOffloadManager) -> None:
    mgr.detach()
    if eng.high_expert is not None:
        eng.high_expert.to("cpu")
    if eng.low_expert is not None:
        eng.low_expert.to("cpu")
    eng._active_on_primary = None
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def sample_v2_with_telemetry(
    solver_v2: NeDODualExpertODESolverV2,
    eng: Wan22A14BFP8Engine,
    pe: torch.Tensor,
    ne: torch.Tensor,
    z_init: torch.Tensor,
    cond_20ch: torch.Tensor,
    guidance_scale: float = 3.5,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Run NeDO v2 DAgger (8st learned sigmas) + capture internal s_global / s_local / d_raw telemetry,
    then also produce the InnerRefiner (FULL) latent with ZERO extra DiT calls!"""
    dev = eng.primary_device
    sigmas = solver_v2.sigma_sched.get_sigmas().to(device=dev, dtype=torch.float32)
    num_steps = len(sigmas) - 1
    z_t = z_init.to(device=dev, dtype=torch.float32).clone()
    cond_dev = cond_20ch.to(device=dev, dtype=torch.float32)
    pe_dev = pe.to(device=dev, dtype=eng.compute_dtype)
    ne_dev = ne.to(device=dev, dtype=eng.compute_dtype)
    boundary_ts = 900.0

    hist = SolverHistoryV2()
    step_logs = []

    # Hook dir_head and local_scale_head on both branches to capture exact internal spikes!
    captured = {}
    def _mk_hook(key):
        def _h(mod, inp, out):
            captured[key] = out.detach()
        return _h
    hooks = [
        solver_v2.solver_hi.dir_head.register_forward_hook(_mk_hook("d_raw")),
        solver_v2.solver_hi.local_scale_head.register_forward_hook(_mk_hook("ls_raw")),
        solver_v2.solver_lo.dir_head.register_forward_hook(_mk_hook("d_raw")),
        solver_v2.solver_lo.local_scale_head.register_forward_hook(_mk_hook("ls_raw")),
    ]

    t0 = time.perf_counter()
    dit_sec = 0.0
    try:
        for k in range(num_steps):
            s_cur, s_nxt = sigmas[k], sigmas[k + 1]
            t_scalar = float(s_cur.item() * 1000.0)
            is_low = t_scalar < boundary_ts
            cur_eid = 1 if is_low else 0
            t_val = torch.tensor([t_scalar], device=dev, dtype=torch.float32)
            vc, vu, s_dit, _ = eng.predict_cfg_pair(
                torch.cat([z_t, cond_dev], dim=1), t_val, pe_dev, ne_dev, is_low
            )
            dit_sec += s_dit
            captured.clear()
            eid_t = torch.tensor([float(cur_eid)], device=dev, dtype=torch.float32)
            z_next, v_eff_actual, s_glob_new, v_cfg = solver_v2.step_velocity(
                z_t=z_t, v_cond=vc, v_uncond=vu,
                sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                expert_id=eid_t, guidance_scale=guidance_scale,
                v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                scale_global_prev=hist.scale_global,
            )
            d_raw = captured.get("d_raw")
            ls_raw = captured.get("ls_raw")
            s_loc = torch.exp(0.35 * torch.tanh(ls_raw)) if ls_raw is not None else torch.ones(1)
            step_logs.append({
                "k": k, "sigma": round(float(s_cur.item()), 4), "eid": cur_eid,
                "s_global": round(float(s_glob_new.item()), 4),
                "s_local_max": round(float(s_loc.max().item()), 4),
                "d_raw_max": round(float(d_raw.abs().max().item()), 4) if d_raw is not None else 0.0,
                "d_raw_rms": round(float(d_raw.pow(2).mean().sqrt().item()), 4) if d_raw is not None else 0.0,
                "z_std": round(float(z_next.std().item()), 4),
                "z_absmax": round(float(z_next.abs().max().item()), 4),
            })
            h_k = float((s_cur - s_nxt).clamp(min=1e-5).item())
            hist.push(v_cfg, v_eff_actual, h_k, cur_eid, s_glob_new, max_his=3)
            z_t = z_next
    finally:
        for h in hooks:
            h.remove()

    z_dagger = z_t.clone()
    z_full = solver_v2.refine_final(z_dagger)
    tel = {
        "dit_sec": round(dit_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "s_global_min": min(s["s_global"] for s in step_logs),
        "s_local_max": max(s["s_local_max"] for s in step_logs),
        "d_raw_max": max(s["d_raw_max"] for s in step_logs),
        "d_raw_rms_max": max(s["d_raw_rms"] for s in step_logs),
        "z_absmax": max(s["z_absmax"] for s in step_logs),
        "steps": step_logs,
    }
    return z_dagger, z_full, tel


# ---- Artifact-Sensitive & Standard Video Metrics ----

class VGG16Perceptual(nn.Module):
    def __init__(self, device: str = "cuda:0"):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features.eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.s1 = nn.Sequential(*list(vgg[:9]))    # relu2_2
        self.s2 = nn.Sequential(*list(vgg[9:16]))  # relu3_3
        self.s3 = nn.Sequential(*list(vgg[16:23])) # relu4_3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def dist(self, vid_a: np.ndarray, vid_b: np.ndarray) -> float:
        """Mean L1 feature distance over sampled frames (vid uint8 [T, H, W, 3])."""
        dev = self.mean.device
        T = vid_a.shape[0]
        idxs = np.linspace(1, T - 1, min(8, T - 1), dtype=int)
        ta = torch.from_numpy(vid_a[idxs]).permute(0, 3, 1, 2).float().to(dev) / 255.0
        tb = torch.from_numpy(vid_b[idxs]).permute(0, 3, 1, 2).float().to(dev) / 255.0
        ta = (ta - self.mean) / self.std
        tb = (tb - self.mean) / self.std
        total = 0.0
        for s in (self.s1, self.s2, self.s3):
            ta, tb = s(ta), s(tb)
            # Unit-normalize channels (LPIPS convention)
            na = ta / (ta.norm(dim=1, keepdim=True) + 1e-6)
            nb = tb / (tb.norm(dim=1, keepdim=True) + 1e-6)
            total += float((na - nb).pow(2).sum(dim=1).mean().item())
        return total / 3.0


def compute_ssim_frame(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64) / 255.0
    b = b.astype(np.float64) / 255.0
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    vals = []
    for ch in range(3):
        x, y = a[..., ch], b[..., ch]
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(), y.var()
        cov = ((x - mx) * (y - my)).mean()
        vals.append(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))
    return float(np.mean(vals))


def compute_video_intrinsic_artifacts(vid: np.ndarray) -> dict:
    """Reference-free artifact metrics (works on Teacher too!)."""
    T, H, W, _ = vid.shape
    hb_list, vb_list, lap_list = [], [], []
    cy, cx = H // 2, W // 2
    ymask = np.abs(np.arange(H) - cy) > 12
    xmask = np.abs(np.arange(W) - cx) > 12
    for t in range(T):
        g = vid[t].astype(np.float32).mean(axis=-1)
        F2 = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
        fmean = float(F2.mean()) + 1e-6
        hb = float(F2[ymask, max(0, cx - 2):min(W, cx + 3)].mean()) / fmean
        vb = float(F2[max(0, cy - 2):min(H, cy + 3), xmask].mean()) / fmean
        hb_list.append(hb)
        vb_list.append(vb)
        lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        lap_list.append(float(lap.var()))
    fdiffs = np.abs(vid[1:].astype(np.float32) - vid[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
    lap_f0 = max(lap_list[0], 1e-3)
    lap_end = float(np.mean(lap_list[max(1, T - 4):]))
    return {
        "hband_mean": round(float(np.mean(hb_list[1:])), 3),
        "hband_max": round(float(np.max(hb_list[1:])), 3),
        "vband_mean": round(float(np.mean(vb_list[1:])), 3),
        "lap_f0": round(lap_f0, 1),
        "lap_end": round(lap_end, 1),
        "sharp_retention": round(lap_end / lap_f0, 3),
        "fdiff_mean": round(float(fdiffs.mean()), 2),
        "fdiff_max": round(float(fdiffs.max()), 2),
    }


def compute_pairwise_metrics(
    pred_vid: np.ndarray,
    ref_vid: np.ndarray,
    pred_lat: torch.Tensor,
    ref_lat: torch.Tensor,
    vgg: VGG16Perceptual,
) -> dict:
    T = pred_vid.shape[0]
    lat_rmse = float((pred_lat.float().cpu() - ref_lat.float().cpu()).pow(2).mean().sqrt().item())
    psnrs, ssims = [], []
    for t in range(T):
        mse = float(((pred_vid[t].astype(np.float32) - ref_vid[t].astype(np.float32)) ** 2).mean())
        psnrs.append(10.0 * math.log10(255.0 ** 2 / max(mse, 1e-6)))
        ssims.append(compute_ssim_frame(pred_vid[t], ref_vid[t]))
    # Exclude f0 for fair motion evaluation
    psnr_no0 = psnrs[1:]
    half = max(1, T // 2)
    df_pred = np.abs(pred_vid[1:].astype(np.float32) - pred_vid[:-1].astype(np.float32))
    df_ref = np.abs(ref_vid[1:].astype(np.float32) - ref_vid[:-1].astype(np.float32))
    temp_err = float(np.abs(df_pred - df_ref).mean())
    vgg_d = vgg.dist(pred_vid, ref_vid)
    intr = compute_video_intrinsic_artifacts(pred_vid)
    ref_intr = compute_video_intrinsic_artifacts(ref_vid)
    return {
        "lat_rmse": round(lat_rmse, 4),
        "psnr_mean": round(float(np.mean(psnrs)), 2),
        "psnr_last_half": round(float(np.mean(psnrs[half:])), 2),
        "psnr_min": round(float(np.min(psnr_no0)), 2),
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "ssim_min": round(float(np.min(ssims[1:])), 4),
        "vgg_dist": round(vgg_d, 4),
        "temp_flicker_err": round(temp_err, 2),
        "hband_ratio_vs_teacher": round(intr["hband_mean"] / max(ref_intr["hband_mean"], 1e-3), 3),
        **intr,
    }


def save_comparison_grid(
    out_path: Path,
    title: str,
    rows: list[tuple[str, np.ndarray]],
    n_cols: int = 5,
) -> None:
    """Save crisp multi-row comparison strip (rows = methods, cols = sampled frames)."""
    T, H, W, _ = rows[0][1].shape
    idxs = np.linspace(0, T - 1, n_cols, dtype=int)
    target_h = 220 if H >= W else 170
    scale = target_h / H
    tw, th = int(round(W * scale)), int(round(H * scale))
    label_w = 185
    header_h = 28
    pad = 4
    canvas_w = label_w + n_cols * (tw + pad) + pad
    canvas_h = header_h + len(rows) * (th + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(245, 245, 250))

    for r_idx, (label, vid) in enumerate(rows):
        y0 = header_h + r_idx * (th + pad)
        draw.text((8, y0 + th // 2 - 12), label, fill=(230, 235, 245))
        for c_idx, f_idx in enumerate(idxs):
            x0 = label_w + c_idx * (tw + pad)
            im = Image.fromarray(vid[f_idx]).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            if r_idx == 0:
                draw.text((x0 + 4, y0 + 4), f"f{f_idx}", fill=(255, 240, 80))
    canvas.save(out_path)


def main():
    assert torch.cuda.is_available(), "No CUDA!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[4080-Validation] Running on GPU 0: {gpu_name} ({torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB)", flush=True)
    assert "4080" in gpu_name, f"Expected RTX 4080, got {gpu_name}! Use CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0"

    # Build test cases
    cases = [
        # ---- SUITE 1: Controlled Landscape 16:9 vs Zero-Shot Vertical 9:16 (same pixel count 225k, 17f) ----
        dict(
            id="s1_labcoat_land_640x352_17f", suite="S1_landscape_in_domain",
            img_src="davis:lab-coat", fit="crop", width=640, height=352, frames=17, seed=42, offload=0,
            prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion.",
            methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s1_labcoat_vert_352x640_17f", suite="S1_vertical_zero_shot",
            img_src="davis:lab-coat", fit="crop", width=352, height=640, frames=17, seed=42, offload=0,
            prompt="A scientist in a white lab coat speaks and turns their head smoothly inside a bright laboratory, sharp facial details, natural motion.",
            methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s1_parkour_land_640x352_17f", suite="S1_landscape_in_domain",
            img_src="davis:parkour", fit="crop", width=640, height=352, frames=17, seed=43, offload=0,
            prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges.",
            methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s1_parkour_vert_352x640_17f", suite="S1_vertical_zero_shot",
            img_src="davis:parkour", fit="crop", width=352, height=640, frames=17, seed=43, offload=0,
            prompt="An athletic parkour runner leaps smoothly across concrete rooftops with crisp dynamic motion and sharp architectural edges.",
            methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s1_dog_land_640x352_17f", suite="S1_landscape_in_domain",
            img_src="davis:dog", fit="crop", width=640, height=352, frames=17, seed=44, offload=0,
            prompt="A brown dog walks happily forward across an outdoor courtyard with crisp detailed fur texture and natural daylight.",
            methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s1_dog_vert_352x640_17f", suite="S1_vertical_zero_shot",
            img_src="davis:dog", fit="crop", width=352, height=640, frames=17, seed=44, offload=0,
            prompt="A brown dog walks happily forward across an outdoor courtyard with crisp detailed fur texture and natural daylight.",
            methods=["teacher_40", "unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        # ---- SUITE 2: Studio Artifact Root-Cause Diagnosis: 480x832 (9:16) x 65f pad vs crop ----
        dict(
            id="s2_labcoat_vert_480x832_65f_pad", suite="S2_studio_480x832_65f_pad",
            img_src="davis:lab-coat", fit="pad", width=480, height=832, frames=65, seed=42, offload=8,
            prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory.",
            methods=["teacher_40", "unipc_8", "nedo_v2_8"],
        ),
        dict(
            id="s2_labcoat_vert_480x832_65f_crop", suite="S2_studio_480x832_65f_crop",
            img_src="davis:lab-coat", fit="crop", width=480, height=832, frames=65, seed=42, offload=8,
            prompt="A scientist in a white lab coat turns toward the camera and walks forward smoothly inside a bright laboratory.",
            methods=["teacher_40", "unipc_8", "nedo_v2_8"],
        ),
        # ---- SUITE 3: Claim #4 OOD Aspect Ratio (1:1) & Non-DAVIS Synthetic Domain ----
        dict(
            id="s3_dj_square_480x480_17f", suite="S3_ood_square_dark_indoor",
            img_src="davis:disc-jockey", fit="crop", width=480, height=480, frames=17, seed=45, offload=2,
            prompt="A disc jockey in a dimly lit club moves his hands over turntables under neon stage lights, sharp facial expression.",
            methods=["teacher_40", "unipc_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s3_synth_editorial_land_640x352_17f", suite="S3_ood_non_davis_domain_land",
            img_src="synth:editorial", fit="crop", width=640, height=352, frames=17, seed=46, offload=0,
            prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes.",
            methods=["teacher_40", "unipc_8", "nedo_v1_8", "nedo_v2_8"],
        ),
        dict(
            id="s3_synth_editorial_vert_352x640_17f", suite="S3_ood_non_davis_domain_vert",
            img_src="synth:editorial", fit="crop", width=352, height=640, frames=17, seed=46, offload=0,
            prompt="A smooth slow cinematic camera pan across crisp modern graphic architectural buildings and bold geometric shapes.",
            methods=["teacher_40", "unipc_8", "nedo_v1_8", "nedo_v2_8"],
        ),
    ]

    # 1. Pre-encode all unique prompts via UMT5-XXL (cached!) BEFORE loading 14B experts
    eng = Wan22A14BFP8Engine(placement="5090_swap", primary_device="cuda:0")
    all_prompts = list(dict.fromkeys([c["prompt"] for c in cases] + [DEFAULT_NEG_PROMPT]))
    print(f"[4080-Validation] Encoding {len(all_prompts)} unique prompt(s)...", flush=True)
    prompt_embs = eng.encode_prompts(all_prompts)
    eng.unload_text_encoder()

    # 2. Load VAE on GPU to pre-encode all case initial conditions, then park VAE on CPU!
    eng.load_vae("cuda:0")
    cond_cache = {}
    for c in cases:
        if c["img_src"].startswith("davis:"):
            scene = c["img_src"].split(":", 1)[1]
            raw_img = Image.open(DAVIS_DIR / scene / "00000.jpg")
        else:
            raw_img = make_synthetic_editorial_image(800, 800)
        img_fit = fit_image(raw_img, c["width"], c["height"], c["fit"])
        cond_cache[c["id"]] = eng.prepare_i2v_condition(img_fit, c["height"], c["width"], c["frames"]).cpu()
    eng.vae.to("cpu")
    torch.cuda.empty_cache()

    # 3. Load solvers on CPU (we'll move tiny 7.6M / 279K solver to GPU only during step or keep resident — 30 MB!)
    ck_v1 = torch.load(V1_CKPT, map_location="cpu", weights_only=False)
    solver_v1 = NeDOVideoODESolver(**ck_v1["model_kwargs"]).eval()
    solver_v1.load_state_dict(ck_v1.get("state_dict") or ck_v1["model"])

    ck_v2 = torch.load(V2_SHARP_CKPT, map_location="cpu", weights_only=False)
    solver_v2 = NeDODualExpertODESolverV2(**ck_v2["model_kwargs"]).eval()
    solver_v2.load_state_dict(ck_v2["state_dict"], strict=True)

    # 4. Load both 14B FP8 experts into CPU RAM first (safe 16 GB startup)
    print("[4080-Validation] Loading High-Noise & Low-Noise 14B FP8 experts to CPU RAM...", flush=True)
    from nedo_diff.wan22_a14b_fp8_engine import load_wan22_a14b_fp8_expert
    eng.high_expert = load_wan22_a14b_fp8_expert(eng.high_path, device="cpu", compute_dtype=eng.compute_dtype)
    eng.low_expert = load_wan22_a14b_fp8_expert(eng.low_path, device="cpu", compute_dtype=eng.compute_dtype)
    eng._active_on_primary = None

    mgr = DynamicBlockOffloadManager("cuda:0")
    vgg_cpu = None  # loaded on GPU only during decode/eval phase when experts are parked on CPU!

    results = {
        "gpu": gpu_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cases": {},
    }

    t_all = time.perf_counter()
    for ci, c in enumerate(cases):
        cid = c["id"]
        W, H, F_num = c["width"], c["height"], c["frames"]
        offload = c["offload"]
        print(f"\n================ [{ci+1}/{len(cases)}] {cid} ({W}x{H}, {F_num}f, fit={c['fit']}, offload={offload}) ================", flush=True)

        # Attach offload-aware predict_cfg_pair
        eng.predict_cfg_pair = make_offload_predict_cfg_pair(eng, offload, mgr)

        cond_dev = cond_cache[cid].to("cuda:0")
        pe = prompt_embs[c["prompt"]]
        ne = prompt_embs[DEFAULT_NEG_PROMPT]
        T_lat = (F_num - 1) // 4 + 1
        gen = torch.Generator(device="cuda:0").manual_seed(c["seed"])
        z_init = torch.randn((1, 16, T_lat, H // 8, W // 8), generator=gen, device="cuda:0", dtype=torch.float32)

        latents: dict[str, torch.Tensor] = {}
        timings: dict[str, float] = {}
        v2_tel = None

        # Run all requested DiT sampling methods
        if "teacher_40" in c["methods"]:
            print(f"  -> Running Official UniPC 40st Teacher...", flush=True)
            res = eng.sample_baseline("unipc", pe, ne, z_init, cond_dev, num_steps=40, flow_shift=5.0, guidance_scale=3.5)
            latents["teacher_40"] = res["latent"].cpu()
            timings["teacher_40"] = round(res["dit_sec"], 2)
            print(f"     done in {res['dit_sec']:.1f}s (swap {res['swap_sec']:.1f}s)", flush=True)

        if "unipc_8" in c["methods"]:
            print(f"  -> Running Official UniPC 8st...", flush=True)
            res = eng.sample_baseline("unipc", pe, ne, z_init, cond_dev, num_steps=8, flow_shift=5.0, guidance_scale=3.5)
            latents["unipc_8"] = res["latent"].cpu()
            timings["unipc_8"] = round(res["dit_sec"], 2)

        if "euler_8" in c["methods"]:
            print(f"  -> Running Euler 8st...", flush=True)
            res = eng.sample_baseline("euler", pe, ne, z_init, cond_dev, num_steps=8, flow_shift=5.0, guidance_scale=3.5)
            latents["euler_8"] = res["latent"].cpu()
            timings["euler_8"] = round(res["dit_sec"], 2)

        if "nedo_v1_8" in c["methods"]:
            print(f"  -> Running NeDO v1 Sharp 8st (16-clip)...", flush=True)
            solver_v1.to("cuda:0")
            sig, ts = make_flow_sigmas(8, flow_shift=5.0)
            res = solver_v1.sample_wan22_a14b_i2v(eng, pe, ne, z_init, cond_dev, sig, ts, guidance_scale=3.5)
            latents["nedo_v1_8"] = res["latent"].cpu()
            timings["nedo_v1_8"] = round(res["dit_sec"], 2)
            solver_v1.to("cpu")

        if "nedo_v2_8" in c["methods"]:
            print(f"  -> Running NeDO v2 DAgger + FULL 8st (48-clip)...", flush=True)
            solver_v2.to("cuda:0")
            z_dag, z_full, v2_tel = sample_v2_with_telemetry(solver_v2, eng, pe, ne, z_init, cond_dev, guidance_scale=3.5)
            latents["nedo_v2_dagger_8"] = z_dag.cpu()
            latents["nedo_v2_full_8"] = z_full.cpu()
            timings["nedo_v2_dagger_8"] = v2_tel["dit_sec"]
            timings["nedo_v2_full_8"] = v2_tel["dit_sec"]
            solver_v2.to("cpu")

        # Park experts on CPU so VAE decode + VGG-16 have the full 16 GB RTX 4080!
        del cond_dev, z_init
        park_all_experts_cpu(eng, mgr)

        eng.vae.to("cuda:0")
        if vgg_cpu is None:
            vgg_cpu = VGG16Perceptual("cuda:0")
        else:
            vgg_cpu.to("cuda:0")

        decoded: dict[str, np.ndarray] = {}
        for mname, lat in latents.items():
            decoded[mname] = eng.decode_video(lat)

        ref_vid = decoded["teacher_40"]
        ref_lat = latents["teacher_40"]
        teacher_intr = compute_video_intrinsic_artifacts(ref_vid)

        case_metrics = {
            "suite": c["suite"],
            "width": W, "height": H, "frames": F_num, "fit": c["fit"], "img_src": c["img_src"],
            "teacher_40_intrinsic": teacher_intr,
            "teacher_40_dit_sec": timings["teacher_40"],
            "v2_telemetry": v2_tel,
            "methods": {},
        }

        print(f"  [Teacher 40st intrinsic] hband={teacher_intr['hband_mean']:.2f} vband={teacher_intr['vband_mean']:.2f} sharp_ret={teacher_intr['sharp_retention']:.3f} fdiff={teacher_intr['fdiff_mean']:.2f}", flush=True)
        for mname in latents:
            if mname == "teacher_40":
                continue
            pm = compute_pairwise_metrics(decoded[mname], ref_vid, latents[mname], ref_lat, vgg_cpu)
            pm["dit_sec"] = timings[mname]
            case_metrics["methods"][mname] = pm
            print(
                f"  [{mname:16s}] latRMSE={pm['lat_rmse']:.4f} | PSNR={pm['psnr_mean']:.2f} (lastH={pm['psnr_last_half']:.2f}, min={pm['psnr_min']:.2f}) | "
                f"SSIM={pm['ssim_mean']:.4f} (min={pm['ssim_min']:.4f}) | VGG={pm['vgg_dist']:.4f} | "
                f"hband={pm['hband_mean']:.2f} ({pm['hband_ratio_vs_teacher']:.2f}x) | sharpRet={pm['sharp_retention']:.3f} | fErr={pm['temp_flicker_err']:.2f}",
                flush=True,
            )

        if v2_tel is not None:
            print(
                f"  [v2 Telemetry]     s_glob_min={v2_tel['s_global_min']:.3f} | s_loc_max={v2_tel['s_local_max']:.3f} | "
                f"d_raw_max={v2_tel['d_raw_max']:.3f} | z_absmax={v2_tel['z_absmax']:.2f}",
                flush=True,
            )

        # Save clean public comparison contact grid
        grid_rows = [("UniPC 40st\n(Teacher)", decoded["teacher_40"])]
        label_map = {
            "unipc_8": "UniPC 8st",
            "euler_8": "Euler 8st",
            "nedo_v1_8": "NeDO v1 8st\n(16-clip)",
            "nedo_v2_dagger_8": "NeDO v2 DAgger\n8st (48-clip)",
            "nedo_v2_full_8": "NeDO v2 FULL\n8st (+Refiner)",
        }
        for k_m in ["unipc_8", "euler_8", "nedo_v1_8", "nedo_v2_dagger_8", "nedo_v2_full_8"]:
            if k_m in decoded:
                m_d = case_metrics["methods"][k_m]
                lbl = f"{label_map[k_m]}\nRMSE {m_d['lat_rmse']:.3f} | minP {m_d['psnr_min']:.1f}\nVGG {m_d['vgg_dist']:.3f} | HB {m_d['hband_mean']:.1f}"
                grid_rows.append((lbl, decoded[k_m]))
        grid_path = OUT_DIR / f"val4080_{cid}.png"
        save_comparison_grid(grid_path, f"{cid} ({W}x{H}, {F_num}f, fit={c['fit']}) — RTX 4080 Validation", grid_rows)
        case_metrics["strip_png"] = str(grid_path)

        results["cases"][cid] = case_metrics
        OUT_JSON.write_text(json.dumps(results, indent=2))

        # Park VAE & VGG on CPU before next case
        eng.vae.to("cpu")
        vgg_cpu.to("cpu")
        del decoded, latents
        gc.collect()
        torch.cuda.empty_cache()

    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[4080-Validation] ALL {len(cases)} CASES COMPLETE in {results['total_elapsed_sec']/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
