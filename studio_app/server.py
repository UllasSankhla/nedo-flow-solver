"""NeDO Video Studio — Interactive Image/Text-to-Video Generator & Benchmarking Server.

Dedicated Cleanup Directories:
  - Inputs  (uploaded images):       /mnt/disk2/deflow/studio/inputs/
  - Outputs (MP4s, GIFs, resized):   /mnt/disk2/deflow/studio/outputs/
  - Logs    (studio.log, jsonl):     /mnt/disk2/deflow/studio/logs/

Runs on http://0.0.0.0:8089 alongside the experiment dashboard on :8088.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.ode_solver import (
    NeDOOmniODESolver,
    NeDOVideoODESolver,
    TEACHER_SUBGRIDS,
    make_flow_sigmas,
    make_minimax_h3_sigmas,
)
from nedo_diff.prompt_cache import PROMPT_CACHE, hash_text_prompt, hash_vl_prompt
from nedo_diff.video_viz import video_tensor_to_uint8
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT, decode_wan_latent

STUDIO_ROOT = Path("/mnt/disk2/deflow/studio")
INPUTS_DIR = STUDIO_ROOT / "inputs"
OUTPUTS_DIR = STUDIO_ROOT / "outputs"
LOGS_DIR = STUDIO_ROOT / "logs"
APP_DIR = Path("/mnt/disk2/deflow/studio_app")

for _d in (INPUTS_DIR, OUTPUTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BENCHMARK_JSONL = LOGS_DIR / "benchmarks.jsonl"
LOG_FILE = LOGS_DIR / "studio.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
logger = logging.getLogger("nedo_studio")


# ======================== IMAGE DOWNSCALING & POST-UPSCALING ========================

def snap_dim(val: int, mult: int = 32, min_v: int = 256, max_v: int = 1280) -> int:
    snapped = int(round(val / mult) * mult)
    return max(min_v, min(max_v, snapped))


def resize_input_image(img: Image.Image, target_w: int, target_h: int, fit_mode: str = "crop") -> Image.Image:
    """Downscale/fit input PIL image cleanly to exact (target_w, target_h) with Lanczos."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if fit_mode == "stretch":
        return img.resize((target_w, target_h), Image.LANCZOS)
    elif fit_mode == "pad":
        src_w, src_h = img.size
        scale = min(target_w / src_w, target_h / src_h)
        nw = max(1, int(round(src_w * scale)))
        nh = max(1, int(round(src_h * scale)))
        resized = img.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
        return canvas
    else:  # "crop" (smart center-crop + Lanczos downscale — zero distortion!)
        return ImageOps.fit(img, (target_w, target_h), method=Image.LANCZOS, centering=(0.5, 0.5))


def upscale_frames_sharp(frames_u8: np.ndarray, out_w: int, out_h: int, sharpen_amt: float = 0.35) -> np.ndarray:
    """Fast, crisp Lanczos4 + luma-only unsharp mask spatial upscaler (no color fringing!)."""
    T, H, W, _ = frames_u8.shape
    if H == out_h and W == out_w:
        return frames_u8
    out = np.empty((T, out_h, out_w, 3), dtype=np.uint8)
    for t in range(T):
        up = cv2.resize(frames_u8[t], (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        if sharpen_amt > 0.0:
            ycrcb = cv2.cvtColor(up, cv2.COLOR_RGB2YCrCb)
            y = ycrcb[:, :, 0].astype(np.float32)
            blur = cv2.GaussianBlur(y, (0, 0), sigmaX=1.0)
            y_sharp = np.clip(y + sharpen_amt * (y - blur), 0, 255).astype(np.uint8)
            ycrcb[:, :, 0] = y_sharp
            up = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        out[t] = up
    return out


def encode_mp4_h264(frames_u8: np.ndarray, mp4_path: Path, fps: int = 16) -> None:
    """Encode [T, H, W, 3] RGB uint8 -> browser-compatible H.264 yuv420p MP4 via ffmpeg."""
    T, H, W, _ = frames_u8.shape
    # Ensure even H/W for yuv420p
    ew, eh = (W // 2) * 2, (H // 2) * 2
    if ew != W or eh != H:
        frames_u8 = frames_u8[:, :eh, :ew, :]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{ew}x{eh}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
        "-preset", "fast", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.communicate(input=frames_u8.tobytes())
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")


# ======================== SMART GPU MODEL MANAGER ========================

class StudioEngineManager:
    """Keeps active model resident on RTX 5090 (fast repeat benchmarks) & cleanly swaps models."""

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.lock = threading.Lock()
        self.active_model: Optional[str] = None
        self.bundle: dict[str, Any] = {}
        self.prompt_cache: dict[tuple[str, str, str], Any] = {}

    def _unload(self) -> None:
        if self.bundle:
            logger.info(f"Unloading active model: {self.active_model}")
            self.bundle.clear()
            self.active_model = None
            gc.collect()
            torch.cuda.empty_cache()

    def _ensure_wan22_i2v(self) -> dict[str, Any]:
        if self.active_model == "wan22_i2v":
            return self.bundle
        self._unload()
        logger.info("Loading Wan2.2-TI2V-5B I2V + 48-ch NeDO-Solver...")
        apply_diffusers_compat()
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

        model_path = "/mnt/disk2/deflow/models/Wan2.2-TI2V-5B-Diffusers"
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)
        pipe.vae.to(self.device).eval()
        pipe.transformer.to(self.device).eval()
        # Text encoder stays on CPU until needed (frees 11.4 GB VRAM so DiT + VAE stay resident!)
        pipe.text_encoder.to("cpu").eval()

        ckpt = torch.load("/mnt/disk2/deflow/outputs/nedo_solver_wan22_i2v_ckpt.pt", map_location="cpu", weights_only=False)
        solver = NeDOVideoODESolver(**ckpt["model_kwargs"]).to(self.device).eval()
        solver.load_state_dict(ckpt["model"])

        self.active_model = "wan22_i2v"
        self.bundle = {"pipe": pipe, "solver": solver}
        return self.bundle

    def _ensure_wan21_t2v(self) -> dict[str, Any]:
        if self.active_model == "wan21_t2v":
            return self.bundle
        self._unload()
        logger.info("Loading Wan2.1-T2V-1.3B + 16-ch NeDO-Solver...")
        apply_diffusers_compat()
        from diffusers import WanPipeline

        pipe = WanPipeline.from_pretrained(
            "/mnt/disk2/deflow/models/Wan2.1-T2V-1.3B-Diffusers",
            torch_dtype=torch.bfloat16,
        ).to(self.device)
        pipe.transformer.eval()
        pipe.vae.eval()
        pipe.text_encoder.eval()

        ckpt = torch.load("/mnt/disk2/deflow/outputs/nedo_solver_wan_ckpt.pt", map_location="cpu", weights_only=False)
        solver = NeDOVideoODESolver(**ckpt["model_kwargs"]).to(self.device).eval()
        solver.load_state_dict(ckpt["model"])

        self.active_model = "wan21_t2v"
        self.bundle = {"pipe": pipe, "solver": solver}
        return self.bundle

    def _encode_wan22_prompt(self, pipe, prompt: str, neg_prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        h_pos = hash_text_prompt("umt5_wan22_5b", prompt)
        h_neg = hash_text_prompt("umt5_wan22_5b", neg_prompt)
        pe_hit = PROMPT_CACHE.get("umt5_wan22_5b", h_pos)
        ne_hit = PROMPT_CACHE.get("umt5_wan22_5b", h_neg)
        if pe_hit is not None and ne_hit is not None:
            return pe_hit.to(self.device), ne_hit.to(self.device)
        # Temporarily move transformer to CPU only if free VRAM < 12 GB, encode on GPU, swap back
        free_gb = torch.cuda.mem_get_info(self.device)[0] / 1e9
        swapped = False
        if free_gb < 12.5:
            pipe.transformer.to("cpu")
            torch.cuda.empty_cache()
            swapped = True
        pipe.text_encoder.to(self.device)
        with torch.no_grad():
            pe, ne = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=neg_prompt,
                do_classifier_free_guidance=True,
                num_videos_per_prompt=1,
                max_sequence_length=512,
                device=self.device,
            )
            pe, ne = pe.to(torch.bfloat16), ne.to(torch.bfloat16)
        pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        if swapped:
            pipe.transformer.to(self.device)
        PROMPT_CACHE.put("umt5_wan22_5b", h_pos, pe.cpu())
        PROMPT_CACHE.put("umt5_wan22_5b", h_neg, ne.cpu())
        return pe.to(self.device), ne.to(self.device)

    @torch.no_grad()
    def _run_one_segment(
        self,
        job: dict[str, Any],
        model_id: str,
        solver_id: str,
        prompt: str,
        neg_prompt: str,
        init_img: Optional[Image.Image],
        gen_w: int,
        gen_h: int,
        num_frames: int,
        num_steps: int,
        guidance_scale: float,
        seed: int,
        low_lora_strength: float = 0.75,
        hybrid_high_steps: int = 4,
    ) -> tuple[np.ndarray, float, float, float]:
        if True:
            t_seg_0 = time.perf_counter()

            if model_id == "wan22_i2v":
                job["stage"] = "Loading Wan2.2-TI2V-5B I2V..."
                b = self._ensure_wan22_i2v()
                pipe, solver = b["pipe"], b["solver"]
                tf = pipe.transformer

                job["stage"] = "Encoding text prompt..."
                t_txt0 = time.perf_counter()
                pe, ne = self._encode_wan22_prompt(pipe, prompt, neg_prompt)
                txt_sec = time.perf_counter() - t_txt0

                apply_diffusers_compat()
                from diffusers import UniPCMultistepScheduler

                sched_cfg = pipe.scheduler.config
                gen = torch.Generator(device=self.device).manual_seed(seed)

                if init_img is not None:
                    img_tensor = pipe.video_processor.preprocess(init_img, height=gen_h, width=gen_w).to(self.device, dtype=torch.float32)
                    z_init, cond, mask = pipe.prepare_latents(
                        image=img_tensor, batch_size=1, num_channels_latents=pipe.vae.config.z_dim,
                        height=gen_h, width=gen_w, num_frames=num_frames,
                        dtype=torch.float32, device=self.device, generator=gen,
                    )
                else:
                    # Pure T2V mode on Wan2.2-TI2V-5B (mask = all 1s, cond = zeros)
                    t_lat = (num_frames - 1) // 4 + 1
                    h_lat = gen_h // 16
                    w_lat = gen_w // 16
                    z_init = torch.randn((1, pipe.vae.config.z_dim, t_lat, h_lat, w_lat), generator=gen, device=self.device, dtype=torch.float32)
                    cond = torch.zeros_like(z_init)
                    mask = torch.ones((1, 1, t_lat, h_lat, w_lat), device=self.device, dtype=torch.float32)

                job["stage"] = f"Denoising ({solver_id}, {num_steps} steps)..."
                torch.cuda.synchronize()
                t_dit0 = time.perf_counter()

                if solver_id in ("nedo", "nedo_sharp", "nedo_v2_dagger", "nedo_v2_sharp"):
                    sig, ts = make_flow_sigmas(num_steps, flow_shift=5.0)
                    z_t = (1.0 - mask) * cond + mask * z_init
                    v_p1 = v_p2 = v_ep = sc_p = None
                    h_prev = 0.1
                    for k in range(num_steps):
                        job["stage"] = f"Denoising with NeDO-Solver: step {k+1}/{num_steps}"
                        s0 = sig[k].to(self.device)
                        s1 = sig[k + 1].to(self.device)
                        t_sc = ts[k].to(self.device)
                        l_in = ((1.0 - mask) * cond + mask * z_t).to(tf.dtype)
                        ts_exp = (mask[0, 0][:, ::2, ::2] * t_sc).flatten().unsqueeze(0)
                        with tf.cache_context("cond"):
                            vc = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=pe, return_dict=False)[0].float()
                        with tf.cache_context("uncond"):
                            vu = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=ne, return_dict=False)[0].float()
                        z_t, v_eff, sc_p = solver.step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s0.view(1), sigma_next=s1.view(1),
                            guidance_scale=guidance_scale, v_prev1=v_p1, v_prev2=v_p2, v_eff_prev=v_ep,
                            h_prev=torch.tensor([h_prev], device=self.device), scale_prev=sc_p,
                            condition=cond, first_frame_mask=mask,
                        )
                        v_p2, v_p1, v_ep = v_p1, vu + guidance_scale * (vc - vu), v_eff
                        h_prev = float((s0 - s1).item())
                    z_out = (1.0 - mask) * cond + mask * z_t
                elif solver_id == "euler":
                    sig, ts = make_flow_sigmas(num_steps, flow_shift=5.0)
                    z_t = z_init.clone()
                    for k in range(num_steps):
                        job["stage"] = f"Denoising with Euler: step {k+1}/{num_steps}"
                        s0, s1 = sig[k].to(self.device), sig[k + 1].to(self.device)
                        t_sc = ts[k].to(self.device)
                        l_in = ((1.0 - mask) * cond + mask * z_t).to(tf.dtype)
                        ts_exp = (mask[0, 0][:, ::2, ::2] * t_sc).flatten().unsqueeze(0)
                        with tf.cache_context("cond"):
                            vc = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=pe, return_dict=False)[0].float()
                        with tf.cache_context("uncond"):
                            vu = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=ne, return_dict=False)[0].float()
                        z_t = z_t + (s1 - s0) * (vu + guidance_scale * (vc - vu))
                    z_out = (1.0 - mask) * cond + mask * z_t
                else:  # Official UniPC
                    sched = UniPCMultistepScheduler.from_config(sched_cfg)
                    sched.set_timesteps(num_steps, device=self.device)
                    z_t = z_init.clone()
                    for k, t_sc in enumerate(sched.timesteps):
                        job["stage"] = f"Denoising with Official UniPC: step {k+1}/{num_steps}"
                        l_in = ((1.0 - mask) * cond + mask * z_t).to(tf.dtype)
                        ts_exp = (mask[0, 0][:, ::2, ::2] * t_sc).flatten().unsqueeze(0)
                        with tf.cache_context("cond"):
                            vc = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=pe, return_dict=False)[0].float()
                        with tf.cache_context("uncond"):
                            vu = tf(hidden_states=l_in, timestep=ts_exp, encoder_hidden_states=ne, return_dict=False)[0].float()
                        z_t = sched.step(vu + guidance_scale * (vc - vu), t_sc, z_t, return_dict=False)[0]
                    z_out = (1.0 - mask) * cond + mask * z_t

                torch.cuda.synchronize()
                dit_sec = time.perf_counter() - t_dit0

                job["stage"] = "Decoding 3D VAE to video frames..."
                t_vae0 = time.perf_counter()
                z_dec = z_out.to(pipe.vae.dtype)
                mean = torch.tensor(pipe.vae.config.latents_mean, device=self.device, dtype=z_dec.dtype).view(1, pipe.vae.config.z_dim, 1, 1, 1)
                std = torch.tensor(pipe.vae.config.latents_std, device=self.device, dtype=z_dec.dtype).view(1, pipe.vae.config.z_dim, 1, 1, 1)
                vid = ((pipe.vae.decode(z_dec * std + mean, return_dict=False)[0].float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu()
                torch.cuda.synchronize()
                vae_sec = time.perf_counter() - t_vae0

            elif model_id == "wan21_t2v":
                job["stage"] = "Loading Wan2.1-T2V-1.3B..."
                b = self._ensure_wan21_t2v()
                pipe, solver = b["pipe"], b["solver"]

                job["stage"] = "Encoding text prompt (checking SHA-256 cache)..."
                t_txt0 = time.perf_counter()
                h_pos1 = hash_text_prompt("umt5_wan21_13b", prompt)
                h_neg1 = hash_text_prompt("umt5_wan21_13b", neg_prompt)
                pe_c = PROMPT_CACHE.get("umt5_wan21_13b", h_pos1)
                ne_c = PROMPT_CACHE.get("umt5_wan21_13b", h_neg1)
                if pe_c is not None and ne_c is not None:
                    pe = pe_c.to(self.device, dtype=pipe.transformer.dtype)
                    ne = ne_c.to(self.device, dtype=pipe.transformer.dtype)
                else:
                    pe, ne = pipe.encode_prompt(
                        prompt=prompt, negative_prompt=neg_prompt,
                        do_classifier_free_guidance=True, num_videos_per_prompt=1,
                        max_sequence_length=256, device=self.device,
                    )
                    pe, ne = pe.to(pipe.transformer.dtype), ne.to(pipe.transformer.dtype)
                    PROMPT_CACHE.put("umt5_wan21_13b", h_pos1, pe.cpu())
                    PROMPT_CACHE.put("umt5_wan21_13b", h_neg1, ne.cpu())
                txt_sec = time.perf_counter() - t_txt0

                gen = torch.Generator(device=self.device).manual_seed(seed)
                t_lat, h_lat, w_lat = (num_frames - 1) // 4 + 1, gen_h // 8, gen_w // 8
                z_init = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=self.device, dtype=torch.float32)

                apply_diffusers_compat()
                from diffusers import UniPCMultistepScheduler

                torch.cuda.synchronize()
                t_dit0 = time.perf_counter()
                if solver_id in ("nedo", "nedo_sharp", "nedo_v2_dagger", "nedo_v2_sharp"):
                    sig, ts = make_flow_sigmas(num_steps, flow_shift=5.0)
                    z_t = z_init.clone()
                    v_p1 = v_p2 = v_ep = sc_p = None
                    h_prev = 0.1
                    for k in range(num_steps):
                        job["stage"] = f"Denoising Wan2.1 with NeDO-Solver: step {k+1}/{num_steps}"
                        s0, s1 = sig[k].to(self.device), sig[k + 1].to(self.device)
                        t_b = ts[k].to(self.device).expand(1)
                        z_in = z_t.to(pipe.transformer.dtype)
                        vc = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=ne, return_dict=False)[0].float()
                        z_t, v_eff, sc_p = solver.step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s0.view(1), sigma_next=s1.view(1),
                            guidance_scale=guidance_scale, v_prev1=v_p1, v_prev2=v_p2, v_eff_prev=v_ep,
                            h_prev=torch.tensor([h_prev], device=self.device), scale_prev=sc_p,
                        )
                        v_p2, v_p1, v_ep = v_p1, vu + guidance_scale * (vc - vu), v_eff
                        h_prev = float((s0 - s1).item())
                    z_out = z_t
                else:
                    cfg = dict(pipe.scheduler.config)
                    cfg["flow_shift"] = 5.0 if num_steps <= 15 else 3.0
                    sched = UniPCMultistepScheduler.from_config(cfg)
                    sched.set_timesteps(num_steps, device=self.device)
                    z_t = z_init.clone()
                    for k, t_sc in enumerate(sched.timesteps):
                        job["stage"] = f"Denoising Wan2.1 with UniPC: step {k+1}/{num_steps}"
                        z_in = z_t.to(pipe.transformer.dtype)
                        t_b = t_sc.expand(1)
                        vc = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=pe, return_dict=False)[0].float()
                        vu = pipe.transformer(hidden_states=z_in, timestep=t_b, encoder_hidden_states=ne, return_dict=False)[0].float()
                        v_cfg = vu + guidance_scale * (vc - vu)
                        if solver_id == "euler":
                            s0, s1 = sched.sigmas[k], sched.sigmas[k + 1]
                            z_t = z_t + (s1 - s0) * v_cfg
                        else:
                            z_t = sched.step(v_cfg, t_sc, z_t, return_dict=False)[0]
                    z_out = z_t

                torch.cuda.synchronize()
                dit_sec = time.perf_counter() - t_dit0

                job["stage"] = "Decoding Wan2.1 VAE..."
                t_vae0 = time.perf_counter()
                vid = decode_wan_latent(pipe.vae, z_out).cpu()
                torch.cuda.synchronize()
                vae_sec = time.perf_counter() - t_vae0

            elif model_id == "wan22_a14b_fp8":
                from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine

                if init_img is None:
                    raise ValueError("Wan2.2-I2V-A14B FP8 requires an input start image!")
                self._unload()
                placement = "5090_gpu_stage" if torch.cuda.device_count() >= 2 else "5090_swap"
                job["stage"] = f"Loading Wan2.2-I2V-A14B FP8 Dual-Expert MoE ({placement})..."
                a14b_eng = Wan22A14BFP8Engine(placement=placement)
                t_txt0 = time.perf_counter()
                job["stage"] = "Encoding prompt via UMT5-XXL..."
                embs = a14b_eng.encode_prompts([prompt, neg_prompt or DEFAULT_NEG_PROMPT])
                pe = embs[prompt]
                ne = embs[neg_prompt or DEFAULT_NEG_PROMPT]
                a14b_eng.unload_text_encoder()
                txt_sec = time.perf_counter() - t_txt0

                a14b_eng.load_vae(self.device)
                cond_20ch = a14b_eng.prepare_i2v_condition(init_img, gen_h, gen_w, num_frames).cpu()
                a14b_eng.vae.to("cpu")
                torch.cuda.empty_cache()

                total_gb = torch.cuda.get_device_properties(self.device).total_memory / 1e9
                is_lightning = solver_id.startswith("lightning_")
                is_hybrid = solver_id in ("hybrid_nedo_hi_ltx_lo", "hybrid_unipc_hi_ltx_lo")
                offload_mgr = None
                if total_gb < 22.0 and placement == "5090_swap":
                    # Safe 16 GB VRAM + 30 GB host RAM mode (RTX 4080):
                    #   1) Lazy single-expert loading: NEVER hold both 14.3 GB experts in CPU RAM at once
                    #      (prevents Linux SSD swap thrashing, cutting ~70s of swap overhead per video!).
                    #   2) Tail-block CPU offload keeps peak VRAM <= 14.5 GB even at 480x832 65f + BF16 LoRA.
                    from nedo_diff.wan22_a14b_fp8_engine import (
                        DEFAULT_LIGHTNING_LORA_DIR,
                        attach_lora_to_fp8_expert,
                        load_wan22_a14b_fp8_expert,
                    )
                    from scripts.validate_wan22_vertical_and_ood_4080 import DynamicBlockOffloadManager

                    T_lat_est = (num_frames - 1) // 4 + 1
                    px_area = gen_h * gen_w
                    base_offload = 10 if (T_lat_est >= 15 or (T_lat_est >= 9 and px_area >= 350000)) else (6 if T_lat_est >= 9 else (4 if px_area >= 220000 else 3))
                    n_offload = base_offload + (2 if (is_lightning or is_hybrid) else 0)
                    lora_hi = f"{DEFAULT_LIGHTNING_LORA_DIR}/high_noise_model.safetensors" if is_lightning else None
                    lora_lo = f"{DEFAULT_LIGHTNING_LORA_DIR}/low_noise_model.safetensors" if (is_lightning or is_hybrid) else None
                    lora_lo_strength = float(low_lora_strength) if is_hybrid else 1.0

                    a14b_eng.high_expert = None
                    a14b_eng.low_expert = None
                    a14b_eng._active_on_primary = None
                    offload_mgr = DynamicBlockOffloadManager(self.device)

                    def _make_lazy_predict(eng, n_off, mgr, l_hi, l_lo, l_lo_str):
                        @torch.no_grad()
                        def _predict(latent_36ch, timestep, prompt_embeds, neg_embeds, is_low_expert):
                            want = "low" if is_low_expert else "high"
                            swap_sec = 0.0
                            if eng._active_on_primary != want:
                                ts = time.perf_counter()
                                mgr.detach()
                                eng.high_expert = None
                                eng.low_expert = None
                                eng._active_on_primary = None
                                gc.collect()
                                torch.cuda.empty_cache()

                                path = eng.low_path if want == "low" else eng.high_path
                                lora_p = l_lo if want == "low" else l_hi
                                lora_str = l_lo_str if want == "low" else 1.0
                                target = load_wan22_a14b_fp8_expert(path, device="cpu", compute_dtype=eng.compute_dtype)
                                if lora_p is not None:
                                    attach_lora_to_fp8_expert(target, lora_p, strength=lora_str)
                                total_blk = len(target.blocks)
                                keep_gpu = max(0, total_blk - n_off)
                                for cname, child in target.named_children():
                                    if cname != "blocks":
                                        child.to(eng.primary_device)
                                if hasattr(target, "scale_shift_table"):
                                    target._parameters["scale_shift_table"] = torch.nn.Parameter(
                                        target.scale_shift_table.data.to(eng.primary_device), requires_grad=False
                                    )
                                for bidx in range(total_blk):
                                    target.blocks[bidx].to(eng.primary_device if bidx < keep_gpu else "cpu")
                                torch.cuda.synchronize(eng.primary_device)
                                if want == "low":
                                    eng.low_expert = target
                                else:
                                    eng.high_expert = target
                                eng._active_on_primary = want
                                mgr.attach(target, n_off)
                                swap_sec = time.perf_counter() - ts

                            expert = eng.low_expert if is_low_expert else eng.high_expert
                            dev = eng.primary_device
                            x_in = latent_36ch.to(device=dev, dtype=eng.compute_dtype)
                            t_in = timestep.to(device=dev)
                            pe_d = prompt_embeds.to(device=dev, dtype=eng.compute_dtype)
                            torch.cuda.synchronize(dev)
                            t0 = time.perf_counter()
                            vc = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=pe_d, return_dict=False)[0].float()
                            if neg_embeds is not None:
                                ne_d = neg_embeds.to(device=dev, dtype=eng.compute_dtype)
                                vu = expert(hidden_states=x_in, timestep=t_in, encoder_hidden_states=ne_d, return_dict=False)[0].float()
                            else:
                                vu = vc
                            torch.cuda.synchronize(dev)
                            dit_sec = time.perf_counter() - t0
                            return vc, vu, dit_sec, swap_sec
                        return _predict

                    job["stage"] = f"Ready for lazy single-expert Wan2.2-A14B FP8 (16 GB safe offload={n_offload} blocks)..."
                    a14b_eng.predict_cfg_pair = _make_lazy_predict(a14b_eng, n_offload, offload_mgr, lora_hi, lora_lo, lora_lo_strength)
                else:
                    a14b_eng.load_experts()
                    if is_lightning or is_hybrid:
                        from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_LIGHTNING_LORA_DIR, attach_lora_to_fp8_expert
                        if is_lightning:
                            job["stage"] = "Attaching lossless BF16 LightX2V 4-Step Lightning LoRAs (~1.0s)..."
                            attach_lora_to_fp8_expert(a14b_eng.high_expert, f"{DEFAULT_LIGHTNING_LORA_DIR}/high_noise_model.safetensors", strength=1.0)
                            attach_lora_to_fp8_expert(a14b_eng.low_expert, f"{DEFAULT_LIGHTNING_LORA_DIR}/low_noise_model.safetensors", strength=1.0)
                        else:
                            job["stage"] = f"Attaching calibrated lossless BF16 Low-Noise Lightning LoRA (strength={low_lora_strength:.2f}, Hybrid mode)..."
                            attach_lora_to_fp8_expert(a14b_eng.low_expert, f"{DEFAULT_LIGHTNING_LORA_DIR}/low_noise_model.safetensors", strength=float(low_lora_strength))

                cond_20ch = cond_20ch.to(self.device)
                gen = torch.Generator(device=self.device).manual_seed(seed)
                z_init = torch.randn(
                    (1, 16, (num_frames - 1) // 4 + 1, gen_h // 8, gen_w // 8),
                    generator=gen, device=self.device, dtype=torch.float32,
                )
                gs = 3.5 if guidance_scale == 5.0 else guidance_scale
                if solver_id in ("hybrid_nedo_hi_ltx_lo", "hybrid_unipc_hi_ltx_lo"):
                    from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
                    from scripts.phaseA_lightning_validation_4080 import make_custom_unipc
                    from scripts.test_hybrid_nedo_hi_ltx_lo_4080 import make_low_sigmas

                    ck = torch.load("/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_offline.pt", map_location="cpu", weights_only=False)
                    v21_hi = NeDODualExpertODESolverV2(**ck["model_kwargs"]).to(self.device).eval()
                    v21_hi.load_state_dict(ck["state_dict"], strict=True)
                    n_hi = max(3, min(8, int(hybrid_high_steps)))
                    if n_hi == v21_hi.sigma_sched.n_hi:
                        hi_sigs = v21_hi.sigma_sched.get_sigmas().to(device=self.device, dtype=torch.float32)[: n_hi + 1]
                    else:
                        # Exact flow-shift=5.0 High-Noise schedule over [1.000 -> 0.900] in n_hi steps
                        t_end = 0.900 / (5.0 - 4.0 * 0.900)
                        ts_hi = np.linspace(1.0, t_end, n_hi + 1)
                        s_list = [(5.0 * float(t)) / (1.0 + 4.0 * float(t)) for t in ts_hi]
                        s_list[0], s_list[-1] = 1.0, 0.900
                        hi_sigs = torch.tensor(s_list, device=self.device, dtype=torch.float32)
                    n_lo = max(2, num_steps - n_hi)
                    lo_sigs = [0.900, 0.650, 0.0] if n_lo == 2 else make_low_sigmas(0.900, n_lo, shift=5.0)

                    use_nedo_hi = solver_id == "hybrid_nedo_hi_ltx_lo"
                    hi_lbl = "NeDO v2.1" if use_nedo_hi else "UniPC"
                    job["stage"] = f"Hybrid Steps 1-{n_hi}: Custom {hi_lbl} High-Noise (CFG={gs:.1f}) -> Steps {n_hi+1}-{n_hi+n_lo}: Low Lightning s={low_lora_strength:.2f} (CFG=1.0)..."
                    z_t = z_init.clone()
                    dit_acc = 0.0
                    if use_nedo_hi:
                        hist = SolverHistoryV2()
                        for k in range(n_hi):
                            s_cur, s_nxt = hi_sigs[k], hi_sigs[k + 1]
                            t_sc = float(s_cur.item() * 1000.0)
                            lat_36 = torch.cat([z_t, cond_20ch], dim=1)
                            vc, vu, s_dit, _ = a14b_eng.predict_cfg_pair(
                                latent_36ch=lat_36,
                                timestep=torch.tensor([t_sc], device=self.device, dtype=torch.float32),
                                prompt_embeds=pe,
                                neg_embeds=ne,
                                is_low_expert=False,
                            )
                            dit_acc += s_dit
                            eid_t = torch.zeros((1,), device=self.device, dtype=torch.float32)
                            z_t, v_act, sg_new, v_cfg = v21_hi.step_velocity(
                                z_t=z_t, v_cond=vc, v_uncond=vu,
                                sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                                expert_id=eid_t, guidance_scale=gs,
                                v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                                h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                                scale_global_prev=hist.scale_global,
                            )
                            hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), 0, sg_new, max_his=3)
                    else:
                        hi_sig_list = [float(x) for x in hi_sigs[:n_hi + 1].detach().cpu()]
                        sched_hi = make_custom_unipc(hi_sig_list, device=self.device)
                        for k in range(n_hi):
                            t_k = sched_hi.timesteps[k]
                            lat_36 = torch.cat([z_t, cond_20ch], dim=1)
                            vc, vu, s_dit, _ = a14b_eng.predict_cfg_pair(
                                latent_36ch=lat_36,
                                timestep=t_k.view(1),
                                prompt_embeds=pe,
                                neg_embeds=ne,
                                is_low_expert=False,
                            )
                            dit_acc += s_dit
                            z_t = sched_hi.step(vu + gs * (vc - vu), t_k, z_t, return_dict=False)[0].float()
                    del v21_hi

                    job["stage"] = f"Hybrid Low-Noise: Lightning LoRA UniPC ({n_lo}st, CFG=1.0, 1 NFE/step)..."
                    sched_lo = make_custom_unipc(lo_sigs, device=self.device)
                    for k in range(n_lo):
                        t_k = sched_lo.timesteps[k]
                        lat_36 = torch.cat([z_t, cond_20ch], dim=1)
                        vc, _, s_dit, _ = a14b_eng.predict_cfg_pair(
                            latent_36ch=lat_36,
                            timestep=t_k.view(1),
                            prompt_embeds=pe,
                            neg_embeds=None,
                            is_low_expert=True,
                        )
                        dit_acc += s_dit
                        z_t = sched_lo.step(vc, t_k, z_t, return_dict=False)[0].float()
                    res_a14b = {"latent": z_t, "dit_sec": dit_acc}
                elif solver_id in ("lightning_4st_nedo_inspan", "lightning_3st_nedo_inspan"):
                    from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2

                    ltx_ckpt = (
                        "/mnt/disk2/deflow/checkpoints/nedo_lightning_3st_inspan.pt"
                        if solver_id == "lightning_3st_nedo_inspan"
                        else "/mnt/disk2/deflow/checkpoints/nedo_lightning_4st_inspan.pt"
                    )
                    ck = torch.load(ltx_ckpt, map_location="cpu", weights_only=False)
                    ltx_solver = NeDODualExpertODESolverV2(**ck["model_kwargs"]).to(self.device).eval()
                    ltx_solver.load_state_dict(ck["state_dict"], strict=True)
                    sigmas = ltx_solver.sigma_sched.get_sigmas().to(device=self.device, dtype=torch.float32)
                    n_s = len(sigmas) - 1
                    job["stage"] = f"Denoising Wan2.2-A14B FP8 + Lightning LoRA + NeDO-Lightning InSpan ({n_s}st, 46K, CFG=1.0)..."
                    z_t = z_init.clone()
                    hist = SolverHistoryV2()
                    dit_acc = 0.0
                    for k in range(n_s):
                        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
                        t_sc = float(s_cur.item() * 1000.0)
                        is_low = (k >= ltx_solver.sigma_sched.n_hi) or (t_sc < 900.0)
                        lat_36 = torch.cat([z_t, cond_20ch], dim=1)
                        vc, _, s_dit, _ = a14b_eng.predict_cfg_pair(
                            latent_36ch=lat_36,
                            timestep=torch.tensor([t_sc], device=self.device, dtype=torch.float32),
                            prompt_embeds=pe,
                            neg_embeds=None,
                            is_low_expert=bool(is_low),
                        )
                        dit_acc += s_dit
                        cur_eid = 1 if is_low else 0
                        eid_t = torch.tensor([float(cur_eid)], device=self.device, dtype=torch.float32)
                        z_t, v_act, sg_new, v_cfg = ltx_solver.step_velocity(
                            z_t=z_t, v_cond=vc, v_uncond=vc,
                            sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
                            expert_id=eid_t, guidance_scale=1.0,
                            v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                            h_hist=hist.h_hist, eid_hist=hist.eid_hist,
                            scale_global_prev=hist.scale_global,
                        )
                        hist.push(v_cfg, v_act, float((s_cur - s_nxt).clamp(min=1e-5).item()), cur_eid, sg_new, max_his=3)
                    res_a14b = {"latent": z_t, "dit_sec": dit_acc}
                    del ltx_solver
                elif solver_id in ("lightning_4st_euler", "lightning_4st_unipc"):
                    # Official LightX2V 4-step distilled recipe: CFG=1.0 (1 NFE/step = 2x faster!), flow_shift=5.0, boundary=0.90
                    sk = "unipc" if solver_id == "lightning_4st_unipc" else "euler"
                    job["stage"] = f"Denoising Wan2.2-A14B FP8 + LightX2V Lightning LoRA ({sk}, {num_steps}st, CFG=1.0, 1 NFE)..."
                    res_a14b = a14b_eng.sample_baseline(
                        sk, pe, ne, z_init, cond_20ch, num_steps=num_steps, flow_shift=5.0, guidance_scale=1.0
                    )
                elif solver_id in ("nedo_v21_full", "nedo_v21_dagger", "nedo_v21_inspan", "nedo_v2_dagger", "nedo_v2_sharp"):
                    from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2

                    v21_map = {
                        "nedo_v21_full": "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_offline.pt",
                        "nedo_v21_dagger": "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_full_dagger.pt",
                        "nedo_v21_inspan": "/mnt/disk2/deflow/checkpoints/nedo_solver_v21_wan22_inspan.pt",
                    }
                    is_sharp = solver_id == "nedo_v2_sharp"
                    if solver_id in v21_map and Path(v21_map[solver_id]).exists():
                        ckpt_path = v21_map[solver_id]
                    else:
                        ckpt_path = (
                            "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_wan22_a14b_fp8_sharp.pt"
                            if is_sharp and Path("/mnt/disk2/deflow/checkpoints/nedo_solver_v2_wan22_a14b_fp8_sharp.pt").exists()
                            else "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_wan22_a14b_fp8_dagger.pt"
                        )
                    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    v2_solver = NeDODualExpertODESolverV2(**ck["model_kwargs"]).to(self.device).eval()
                    v2_solver.load_state_dict(ck["state_dict"], strict=True)
                    use_lsig = (num_steps == 8)
                    sig_arg = None if use_lsig else make_flow_sigmas(num_steps, flow_shift=5.0)[0]
                    job["stage"] = f"Denoising Wan2.2-A14B FP8 with {solver_id} ({num_steps}st)..."
                    res_a14b = v2_solver.sample_wan22_a14b_i2v(
                        a14b_eng, pe, ne, z_init, cond_20ch,
                        sigmas=sig_arg, use_learned_sigmas=use_lsig,
                        guidance_scale=gs, apply_inner_refiner=is_sharp,
                    )
                    del v2_solver
                elif solver_id in ("nedo", "nedo_sharp"):
                    ckpt_path = (
                        "/mnt/disk2/deflow/outputs/nedo_solver_wan22_a14b_fp8_sharp_ckpt.pt"
                        if solver_id == "nedo_sharp" and Path("/mnt/disk2/deflow/outputs/nedo_solver_wan22_a14b_fp8_sharp_ckpt.pt").exists()
                        else "/mnt/disk2/deflow/outputs/nedo_solver_wan22_a14b_fp8_ckpt.pt"
                    )
                    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    a14b_solver = NeDOVideoODESolver(**ck["model_kwargs"]).to(self.device).eval()
                    a14b_solver.load_state_dict(ck.get("state_dict") or ck["model"])
                    sig, ts = make_flow_sigmas(num_steps, flow_shift=5.0)
                    job["stage"] = f"Denoising Wan2.2-A14B FP8 ({solver_id}, {num_steps}st, boundary=0.90)..."
                    res_a14b = a14b_solver.sample_wan22_a14b_i2v(
                        a14b_eng, pe, ne, z_init, cond_20ch, sig, ts, guidance_scale=gs
                    )
                    del a14b_solver
                else:
                    sk = "euler" if solver_id == "euler" else "unipc"
                    job["stage"] = f"Denoising Wan2.2-A14B FP8 ({sk}, {num_steps}st)..."
                    res_a14b = a14b_eng.sample_baseline(
                        sk, pe, ne, z_init, cond_20ch, num_steps=num_steps, flow_shift=5.0, guidance_scale=gs
                    )
                dit_sec = res_a14b["dit_sec"]
                # Free 14B experts before VAE decode on 16 GB cards
                if offload_mgr is not None:
                    offload_mgr.detach()
                a14b_eng.high_expert = None
                a14b_eng.low_expert = None
                gc.collect()
                torch.cuda.empty_cache()
                a14b_eng.vae.to(self.device)
                job["stage"] = "Decoding Wan 16-ch VAE..."
                t_vae0 = time.perf_counter()
                vid_u8 = a14b_eng.decode_video(res_a14b["latent"])
                vid = torch.from_numpy(vid_u8).float().permute(3, 0, 1, 2).unsqueeze(0) / 255.0
                vae_sec = time.perf_counter() - t_vae0
                del a14b_eng
                gc.collect()
                torch.cuda.empty_cache()

            elif model_id == "minimax_h3":
                total_gb = torch.cuda.get_device_properties(self.device).total_memory / 1e9
                if total_gb < 22.0:
                    raise RuntimeError(
                        f"MiniMax-H3 33B INT8 requires >= 22 GB VRAM (RTX 5090). "
                        f"Studio is currently pinned to {torch.cuda.get_device_name(self.device)} ({total_gb:.1f} GB) "
                        f"while RTX 5090 trains NeDO-Solver v2."
                    )
                from nedo_diff.minimax_h3_engine import (
                    decode_minimax_h3_video,
                    encode_fl2va_qwen3vl_int8,
                    encode_minimax_h3_keyframe,
                    encode_prompts_qwen3vl_int8,
                    load_minimax_h3_dit,
                    load_minimax_h3_video_vae,
                )
                self._unload()
                is_i2v = init_img is not None
                job["stage"] = "Encoding Image+Prompt (FL2VA) via Qwen3-VL-32B..." if is_i2v else "Encoding prompt via Qwen3-VL-32B..."
                t_txt0 = time.perf_counter()
                token_tags = None
                kf_latent = None
                if is_i2v:
                    vl_out = encode_fl2va_qwen3vl_int8([("req", prompt, init_img)], device=self.device, use_cache=True)["req"]
                    emb = vl_out["embeds"]
                    token_tags = vl_out["token_tags"]
                    kf_hash = hash_vl_prompt("minimax_h3_kf", "", init_img, extra=f"{gen_h}x{gen_w}")
                    kf_latent = PROMPT_CACHE.get("minimax_h3_kf", kf_hash)
                    if kf_latent is None:
                        job["stage"] = "Encoding Frame-0 keyframe via MiniMax-H3 FP16 VAE..."
                        vae_enc, _, _ = load_minimax_h3_video_vae(self.device)
                        kf_latent = encode_minimax_h3_keyframe(vae_enc, init_img, gen_h, gen_w, seed=42).cpu()
                        PROMPT_CACHE.put("minimax_h3_kf", kf_hash, kf_latent)
                        del vae_enc
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    emb = encode_prompts_qwen3vl_int8([prompt], device=self.device, use_cache=True)[prompt]
                txt_sec = time.perf_counter() - t_txt0

                job["stage"] = "Loading MiniMax-H3 INT8 ConvRot DiT (21 GB)..."
                dit = load_minimax_h3_dit(self.device)
                ref_txt = dit.refine_text(emb.to(self.device))
                kf_dev = kf_latent.to(self.device) if kf_latent is not None else None

                t_lat = (num_frames - 1) // 4 + 1
                h_lat, w_lat = gen_h // 16, gen_w // 16
                aud_t = max(16, int(round(num_frames / 24.0 * 40.0)))
                sv, _ = make_minimax_h3_sigmas(num_steps + 1, shift=12.0)
                sa, _ = make_minimax_h3_sigmas(num_steps + 1, shift=3.0)
                gen = torch.Generator(device=self.device).manual_seed(seed)
                zv = torch.randn((1, 24, t_lat, h_lat, w_lat), generator=gen, device=self.device, dtype=torch.float32)
                za = torch.randn((1, 32, 2, aud_t), generator=gen, device=self.device, dtype=torch.float32)

                def _dit_fwd(zv_in, za_in, sv_f, sa_f):
                    if is_i2v:
                        return dit.forward_fl2va(zv_in, za_in, ref_txt, token_tags, kf_dev, sv_f, sa_f)
                    return dit.forward_t2va(zv_in, za_in, ref_txt, sv_f, sa_f)

                torch.cuda.synchronize()
                t_dit0 = time.perf_counter()
                omni = None
                if solver_id in ("nedo_v2_dagger", "nedo_v2_sharp") and Path("/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_offline.pt").exists():
                    from nedo_diff.ode_solver_omni_v2 import NeDOOmniODESolverV2

                    is_sharp_v2 = solver_id == "nedo_v2_sharp"
                    v2_ckpt = (
                        "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_sharp.pt"
                        if is_sharp_v2 and Path("/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_sharp.pt").exists()
                        else "/mnt/disk2/deflow/checkpoints/nedo_solver_v2_minimax_h3_offline.pt"
                    )
                    ck2 = torch.load(v2_ckpt, map_location="cpu", weights_only=False)
                    omni = NeDOOmniODESolverV2(**ck2["model_kwargs"]).to(self.device).eval()
                    omni.load_state_dict(ck2["state_dict"], strict=True)
                    mode_lbl = "FL2VA I2V" if is_i2v else "T2VA"
                    job["stage"] = f"Denoising MiniMax-H3 {mode_lbl} with NeDO v2 9.4M ({solver_id}, {num_steps}st)..."
                    # Offline fidelity uses learned sigmas on 4/6/8st (28.48 dB @ 512p 8st);
                    # FULL sharp uses native shift=12 on 6/8st (beats 8st Euler at 6st 512p!) and learned on 4st.
                    use_lsig_h3 = (num_steps == 4) if is_sharp_v2 else (num_steps in (4, 6, 8))
                    res_h3 = omni.sample_minimax_h3(
                        dit, ref_txt, zv, za, num_steps=num_steps,
                        use_learned_sigmas=use_lsig_h3,
                        token_tags=token_tags if is_i2v else None,
                        kf_latent=kf_dev if is_i2v else None,
                        apply_inner_refiner=is_sharp_v2,
                    )
                    zv, za = res_h3["z_v"], res_h3["z_a"]
                elif solver_id in ("nedo", "nedo_sharp", "nedo_v2_dagger", "nedo_v2_sharp"):
                    ckpt_path = (
                        "/mnt/disk2/deflow/outputs/nedo_solver_minimax_h3_sharp_ckpt.pt"
                        if solver_id in ("nedo_sharp", "nedo_v2_sharp") and Path("/mnt/disk2/deflow/outputs/nedo_solver_minimax_h3_sharp_ckpt.pt").exists()
                        else "/mnt/disk2/deflow/outputs/nedo_solver_minimax_h3_ckpt.pt"
                    )
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    omni = NeDOOmniODESolver(**ckpt["model_kwargs"]).to(self.device).eval()
                    omni.load_state_dict(ckpt["model"])
                    za_flat = za[0].permute(1, 0, 2).contiguous()
                    vp1 = vp2 = ve_p = hp_v = sc_v = None
                    ap1 = ap2 = ae_p = hp_a = sc_a = None
                    for k in range(len(sv) - 1):
                        mode_lbl = "FL2VA I2V" if is_i2v else "T2VA"
                        job["stage"] = f"Denoising MiniMax-H3 {mode_lbl} with NeDO-Omni v1: step {k+1}/{len(sv)-1}"
                        za_in = za_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
                        vv, va = _dit_fwd(zv, za_in, float(sv[k]), float(sa[k]))
                        va_flat = va[0].permute(1, 0, 2).contiguous()
                        sv0, sv1 = torch.tensor([float(sv[k])], device=self.device), torch.tensor([float(sv[k+1])], device=self.device)
                        sa0 = torch.tensor([float(sa[k]), float(sa[k])], device=self.device)
                        sa1 = torch.tensor([float(sa[k+1]), float(sa[k+1])], device=self.device)
                        hv, ha = (sv0 - sv1).clamp(min=1e-5), (sa0 - sa1).clamp(min=1e-5)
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
                else:
                    for k in range(len(sv) - 1):
                        job["stage"] = f"Denoising MiniMax-H3 with Euler: step {k+1}/{len(sv)-1}"
                        vv, va = _dit_fwd(zv, za, float(sv[k]), float(sa[k]))
                        zv = zv + float(sv[k] - sv[k + 1]) * vv
                        za = za + float(sa[k] - sa[k + 1]) * va
                torch.cuda.synchronize()
                dit_sec = time.perf_counter() - t_dit0

                zv_cpu = zv.cpu()
                del dit, omni, ref_txt, zv, za, kf_dev
                gc.collect()
                torch.cuda.empty_cache()

                job["stage"] = "Decoding MiniMax-H3 FP16 Video VAE..."
                t_vae0 = time.perf_counter()
                vae, lmean, lstd = load_minimax_h3_video_vae(self.device)
                vid = decode_minimax_h3_video(vae, zv_cpu, lmean, lstd)
                del vae
                gc.collect()
                torch.cuda.empty_cache()
                vae_sec = time.perf_counter() - t_vae0
            else:
                raise ValueError(f"Unknown model_id: {model_id}")

            frames_u8 = video_tensor_to_uint8(vid)  # [T, H, W, 3]
            return frames_u8, float(txt_sec), float(dit_sec), float(vae_sec)

    @staticmethod
    def _plan_segments(model_id: str, total_frames: int) -> list[int]:
        """Plan 4k+1 segment frame counts. Runs single-shot up to native window, else seamless I2V chaining."""
        max_single = 97 if model_id == "minimax_h3" else (121 if model_id == "wan21_t2v" else 81)
        if total_frames <= max_single or model_id == "wan21_t2v":
            return [min(total_frames, max_single)]
        # Seamless last-frame chaining: each segment overlaps by 1 anchor frame (dropped on concat)
        seg_cap = 81 if model_id == "minimax_h3" else 65
        step_net = seg_cap - 1  # net new frames added by each full segment after frame 0
        n_segs = max(2, math.ceil((total_frames - 1) / step_net))
        # Distribute frames evenly across n_segs (each 4k+1, >= 17)
        segs: list[int] = []
        rem_net = total_frames - 1
        for i in range(n_segs):
            left = n_segs - i
            want_net = int(round(rem_net / left))
            want_net = max(16, min(step_net, ((want_net + 2) // 4) * 4))
            if i == n_segs - 1:
                want_net = max(8, min(step_net, ((rem_net + 2) // 4) * 4))
            segs.append(want_net + 1)
            rem_net = max(0, rem_net - want_net)
        return segs

    @staticmethod
    def _split_prompt_for_segments(prompt: str, n_segs: int) -> list[str]:
        """Split a prompt chronologically across chained segments with ZERO verbatim repetition
        and explicit background/lighting continuity on continuation segments (Seg 2+).

        Guarantees:
          1. No sentence or action clause is ever repeated across two segments.
          2. The final sentence/beat is NEVER leaked to Segment 1 and is reserved strictly for the last segment.
          3. Continuation segments (Seg 2+) carry a concise non-action background/subject lock so I2V
             handoffs do not drift or morph the background.
        """
        text = prompt.strip()
        if n_segs <= 1 or not text:
            return [text] * max(1, n_segs)

        # 1) Sentence split (handles missing space after period like "walks.She", avoids decimals like "2.5")
        units = [s.strip() for s in re.split(r"(?<=[.!?])(?:\s+|(?=[A-Z]))|\n+", text) if s.strip()]

        # 2) If fewer sentences than segments, split the longest unit at explicit sequential/action clause boundaries
        clause_patterns = [
            r";\s+",
            r",\s*(?=(?:then|next|afterwards|finally)\b)",
            r"\s+and\s+then\s+",
            r",\s*(?=(?:she|he|they|it|the\s+\w+|a\s+\w+)\s+[a-z])",
            r"\s+and\s+(?=(?:starts?|begins?|walks?|turns?|stops?|stands?|gets?|runs?|jumps?|poses?|looks?|smiles?|waves?|lands?|sits?|moves?)\b)",
        ]
        while len(units) < n_segs:
            best_idx = -1
            best_pair: Optional[tuple[str, str]] = None
            best_len = 0
            for idx, u in enumerate(units):
                if len(u) <= best_len:
                    continue
                for pat in clause_patterns:
                    m_hit = re.search(pat, u, flags=re.IGNORECASE)
                    if m_hit:
                        left = u[: m_hit.start()].strip(" ,;")
                        right = u[m_hit.end() :].strip(" ,;")
                        if len(left.split()) >= 3 and len(right.split()) >= 3:
                            best_idx = idx
                            best_pair = (left, right)
                            best_len = len(u)
                            break
            if best_idx < 0 or best_pair is None:
                break
            units = units[:best_idx] + [best_pair[0], best_pair[1]] + units[best_idx + 1 :]

        cont_lock = "Same background, lighting, and subject: "
        m = len(units)

        if m >= n_segs:
            base, rem = m // n_segs, m % n_segs
            out: list[str] = []
            idx = 0
            for i in range(n_segs):
                cnt = base + (1 if i < rem else 0)
                chunk = " ".join(units[idx : idx + cnt])
                out.append(chunk if i == 0 else cont_lock + chunk)
                idx += cnt
            return out

        # 1 <= m < n_segs: NEVER repeat any earlier action verbatim; fill gaps with distinct non-repeating continuations
        mid_bridges = [
            "Continue the ongoing motion smoothly in the exact same background, lighting, and setting without resetting or looping.",
            "Maintain steady continuous motion from the current pose in the exact same background, lighting, and setting.",
            "Carry the motion forward naturally in the exact same background, lighting, and setting without repeating.",
        ]
        if m == 1:
            out = [units[0]]
            for i in range(1, n_segs - 1):
                out.append(mid_bridges[(i - 1) % len(mid_bridges)])
            out.append("Complete the motion naturally to a steady finish in the exact same background, lighting, and setting.")
            return out

        # 1 < m < n_segs: earliest beats first, non-repeating bridge(s) in the middle, final beat strictly last
        head = units[:-1]
        out = []
        for i in range(n_segs - 1):
            if i < len(head):
                out.append(head[i] if i == 0 else cont_lock + head[i])
            else:
                out.append(mid_bridges[(i - len(head)) % len(mid_bridges)])
        out.append(cont_lock + units[-1])
        return out

    @torch.no_grad()
    def generate(
        self,
        job: dict[str, Any],
        model_id: str,
        solver_id: str,
        prompt: str,
        neg_prompt: str,
        init_img: Optional[Image.Image],
        gen_w: int,
        gen_h: int,
        num_frames: int,
        num_steps: int,
        guidance_scale: float,
        seed: int,
        upscale_w: int,
        upscale_h: int,
        fps: int,
        job_id: str,
        low_lora_strength: float = 0.75,
        hybrid_high_steps: int = 4,
    ) -> dict[str, Any]:
        with self.lock:
            t_total_0 = time.perf_counter()
            segs = self._plan_segments(model_id, num_frames)
            seg_prompts = self._split_prompt_for_segments(prompt, len(segs))
            if len(segs) > 1:
                logger.info(f"[{job_id}] Split {len(segs)} segments prompts: {seg_prompts}")
            txt_sec = dit_sec = vae_sec = 0.0
            all_chunks: list[np.ndarray] = []
            cur_img = init_img

            for si, seg_f in enumerate(segs):
                seg_prompt = seg_prompts[si]
                seg_prefix = f"[Seg {si+1}/{len(segs)}, {seg_f}f] " if len(segs) > 1 else ""
                seg_job = job if len(segs) == 1 else {"stage": ""}

                class _StageProxy(dict):
                    def __setitem__(self, k, v):
                        super().__setitem__(k, v)
                        if k == "stage":
                            job["stage"] = seg_prefix + str(v)

                proxy = job if len(segs) == 1 else _StageProxy()
                seg_neg = neg_prompt if si == 0 else (
                    f"{neg_prompt}, changing background, scene cut, morphing environment, repeating previous action"
                )
                seg_u8, ts, ds, vs = self._run_one_segment(
                    job=proxy, model_id=model_id, solver_id=solver_id,
                    prompt=seg_prompt, neg_prompt=seg_neg, init_img=cur_img,
                    gen_w=gen_w, gen_h=gen_h, num_frames=seg_f,
                    num_steps=num_steps, guidance_scale=guidance_scale,
                    seed=seed + si * 101,
                    low_lora_strength=low_lora_strength,
                    hybrid_high_steps=hybrid_high_steps,
                )
                txt_sec += ts
                dit_sec += ds
                vae_sec += vs
                if si == 0:
                    all_chunks.append(seg_u8)
                else:
                    # Drop the 1st frame of continuation segment (exact duplicate of previous last frame)
                    all_chunks.append(seg_u8[1:])
                cur_img = Image.fromarray(seg_u8[-1])

            frames_u8 = np.concatenate(all_chunks, axis=0) if len(all_chunks) > 1 else all_chunks[0]

            # Optional Spatial Upscaling
            t_up0 = time.perf_counter()
            if upscale_w != frames_u8.shape[2] or upscale_h != frames_u8.shape[1]:
                job["stage"] = f"Upscaling {frames_u8.shape[2]}x{frames_u8.shape[1]} -> {upscale_w}x{upscale_h}..."
                frames_u8 = upscale_frames_sharp(frames_u8, upscale_w, upscale_h, sharpen_amt=0.35)
            up_sec = time.perf_counter() - t_up0

            job["stage"] = "Encoding H.264 MP4 & preview GIF..."
            mp4_name = f"{job_id}.mp4"
            gif_name = f"{job_id}.gif"
            encode_mp4_h264(frames_u8, OUTPUTS_DIR / mp4_name, fps=fps)
            # Preview GIF (downscale if wide & gently subsample if very long >120f so browser stays snappy)
            gif_frames = frames_u8
            gif_fps = min(fps, 12)
            if len(gif_frames) > 120:
                stride = max(2, int(math.ceil(len(gif_frames) / 100)))
                gif_frames = gif_frames[::stride]
                gif_fps = max(6, int(round(fps / stride)))
            if gif_frames.shape[2] > 832:
                gh = int(round(gif_frames.shape[1] * (832 / gif_frames.shape[2])))
                gif_frames = np.stack([cv2.resize(f, (832, gh), interpolation=cv2.INTER_AREA) for f in gif_frames])
            imageio.mimsave(str(OUTPUTS_DIR / gif_name), gif_frames, fps=gif_fps, loop=0)

            total_sec = time.perf_counter() - t_total_0
            return {
                "mp4_url": f"/outputs/{mp4_name}",
                "gif_url": f"/outputs/{gif_name}",
                "mp4_path": str(OUTPUTS_DIR / mp4_name),
                "gif_path": str(OUTPUTS_DIR / gif_name),
                "txt_sec": round(txt_sec, 2),
                "dit_sec": round(dit_sec, 2),
                "vae_sec": round(vae_sec, 2),
                "upscale_sec": round(up_sec, 2),
                "total_sec": round(total_sec, 2),
                "out_w": int(frames_u8.shape[2]),
                "out_h": int(frames_u8.shape[1]),
                "out_frames": int(frames_u8.shape[0]),
            }


# ======================== FASTAPI APPLICATION ========================

app = FastAPI(title="NeDO Video Studio")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/inputs", StaticFiles(directory=str(INPUTS_DIR)), name="inputs")

engine = StudioEngineManager(device="cuda:0")
jobs: dict[str, dict[str, Any]] = {}


def _dir_stats(d: Path) -> dict[str, Any]:
    files = [p for p in d.iterdir() if p.is_file()]
    tot_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    return {"path": str(d), "count": len(files), "size_mb": round(tot_mb, 2)}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((APP_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/storage")
def get_storage():
    gpu_name = torch.cuda.get_device_name(engine.device) if torch.cuda.is_available() else "CPU"
    free_b, total_b = torch.cuda.mem_get_info(engine.device) if torch.cuda.is_available() else (0, 0)
    return {
        "gpu_name": gpu_name,
        "gpu_free_gb": round(free_b / 1e9, 2),
        "gpu_total_gb": round(total_b / 1e9, 2),
        "inputs": _dir_stats(INPUTS_DIR),
        "outputs": _dir_stats(OUTPUTS_DIR),
        "logs": _dir_stats(LOGS_DIR),
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    rows = []
    if BENCHMARK_JSONL.exists():
        for line in BENCHMARK_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return {"runs": list(reversed(rows[-50:]))}


@app.post("/api/generate")
async def start_generate(
    prompt: str = Form(...),
    negative_prompt: str = Form(OFFICIAL_WAN_NEG_PROMPT),
    model_id: str = Form("wan22_i2v"),
    solver_id: str = Form("nedo"),
    gen_width: int = Form(832),
    gen_height: int = Form(480),
    num_frames: int = Form(33),
    clip_seconds: Optional[float] = Form(None),
    num_steps: int = Form(8),
    guidance_scale: float = Form(5.0),
    seed: int = Form(42),
    fit_mode: str = Form("crop"),
    upscale_mode: str = Form("none"),
    custom_up_w: int = Form(1280),
    custom_up_h: int = Form(1024),
    fps: int = Form(16),
    low_lora_strength: float = Form(0.75),
    hybrid_high_steps: int = Form(4),
    image: Optional[UploadFile] = File(None),
):
    job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    # Snap dimensions to valid multiples (32 for Wan2.2/MiniMax-H3, 16 for Wan2.1/A14B)
    mult = 32 if model_id in ("wan22_i2v", "minimax_h3") else 16
    gen_w = snap_dim(gen_width, mult, 256, 1280)
    gen_h = snap_dim(gen_height, mult, 256, 1280)
    # Compute frames from clip_seconds if explicitly provided, else use num_frames; snap to 4k + 1 (up to 321f = 20s @ 16fps)
    fps = max(8, min(30, int(fps)))
    if clip_seconds is not None and clip_seconds > 0:
        raw_f = int(round(float(clip_seconds) * fps)) + 1
    else:
        raw_f = int(num_frames)
    max_allowed_f = 121 if model_id == "wan21_t2v" else 321
    num_frames = max(9, min(max_allowed_f, ((raw_f - 1 + 2) // 4) * 4 + 1))
    num_steps = max(3, min(50, int(num_steps)))
    low_lora_strength = max(0.0, min(1.2, float(low_lora_strength)))
    hybrid_high_steps = max(3, min(8, int(hybrid_high_steps)))

    # Compute target upscale dimensions
    if upscale_mode == "1.5x":
        up_w, up_h = int(round(gen_w * 1.5 / 2) * 2), int(round(gen_h * 1.5 / 2) * 2)
    elif upscale_mode == "2.0x":
        up_w, up_h = gen_w * 2, gen_h * 2
    elif upscale_mode == "1280x1024":
        up_w, up_h = 1280, 1024
    elif upscale_mode == "1920x1080":
        up_w, up_h = 1920, 1080
    elif upscale_mode == "custom":
        up_w, up_h = max(256, (custom_up_w // 2) * 2), max(256, (custom_up_h // 2) * 2)
    else:
        up_w, up_h = gen_w, gen_h

    orig_img_url = None
    resized_img_url = None
    orig_size = None
    resized_pil = None

    if image is not None and image.filename:
        raw_bytes = await image.read()
        if raw_bytes:
            pil_in = Image.open(io.BytesIO(raw_bytes))
            pil_in = ImageOps.exif_transpose(pil_in).convert("RGB")
            orig_size = f"{pil_in.width}x{pil_in.height}"
            orig_fname = f"{job_id}_orig.png"
            pil_in.save(INPUTS_DIR / orig_fname)
            orig_img_url = f"/inputs/{orig_fname}"

            resized_pil = resize_input_image(pil_in, gen_w, gen_h, fit_mode=fit_mode)
            res_fname = f"{job_id}_resized_{gen_w}x{gen_h}.png"
            resized_pil.save(OUTPUTS_DIR / res_fname)
            resized_img_url = f"/outputs/{res_fname}"

    gpu_short = torch.cuda.get_device_name(engine.device).replace("NVIDIA GeForce ", "") if torch.cuda.is_available() else "CPU"
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": f"Queued for {gpu_short}...",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": model_id,
        "solver_id": solver_id,
        "prompt": prompt,
        "orig_size": orig_size or "Text-Only",
        "gen_size": f"{gen_w}x{gen_h}",
        "out_size": f"{up_w}x{up_h}",
        "num_frames": num_frames,
        "num_steps": num_steps,
        "fit_mode": fit_mode,
        "upscale_mode": upscale_mode,
        "seed": seed,
        "orig_img_url": orig_img_url,
        "resized_img_url": resized_img_url,
        "result": None,
        "error": None,
    }
    jobs[job_id] = job

    def _worker():
        try:
            job["status"] = "running"
            logger.info(f"[{job_id}] START model={model_id} solver={solver_id} {gen_w}x{gen_h}x{num_frames}f steps={num_steps} up={up_w}x{up_h}")
            res = engine.generate(
                job=job,
                model_id=model_id,
                solver_id=solver_id,
                prompt=prompt,
                neg_prompt=negative_prompt,
                init_img=resized_pil,
                gen_w=gen_w,
                gen_h=gen_h,
                num_frames=num_frames,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                upscale_w=up_w,
                upscale_h=up_h,
                fps=fps,
                job_id=job_id,
                low_lora_strength=low_lora_strength,
                hybrid_high_steps=hybrid_high_steps,
            )
            job["result"] = res
            job["status"] = "done"
            job["stage"] = f"Complete in {res['total_sec']}s"
            record = {
                "job_id": job_id,
                "timestamp": job["created_at"],
                "model_id": model_id,
                "solver_id": f"{solver_id} ({hybrid_high_steps}Hi, s={low_lora_strength:.2f})" if solver_id in ("hybrid_nedo_hi_ltx_lo", "hybrid_unipc_hi_ltx_lo") else solver_id,
                "steps": num_steps,
                "frames": num_frames,
                "orig_size": job["orig_size"],
                "gen_size": job["gen_size"],
                "out_size": f"{res['out_w']}x{res['out_h']}",
                "fit_mode": fit_mode,
                "upscale_mode": upscale_mode,
                "dit_sec": res["dit_sec"],
                "vae_sec": res["vae_sec"],
                "upscale_sec": res["upscale_sec"],
                "total_sec": res["total_sec"],
                "mp4_url": res["mp4_url"],
                "gif_url": res["gif_url"],
                "resized_img_url": resized_img_url,
                "prompt": prompt[:140],
            }
            with open(BENCHMARK_JSONL, "a", encoding="utf-8") as bf:
                bf.write(json.dumps(record) + "\n")
            logger.info(f"[{job_id}] DONE total={res['total_sec']}s dit={res['dit_sec']}s vae={res['vae_sec']}s")
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"[{job_id}] FAILED: {e}\n{tb}")
            job["status"] = "error"
            job["stage"] = f"Error: {e}"
            job["error"] = str(e)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "job": job}


@app.post("/api/unload")
def unload_vram():
    with engine.lock:
        engine._unload()
    free_gb, tot_gb = torch.cuda.mem_get_info("cuda:0")
    return {"status": "unloaded", "free_gb": round(free_gb / 1e9, 2), "total_gb": round(tot_gb / 1e9, 2)}


@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8089, log_level="info")
