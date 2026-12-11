"""Standalone Native Blackwell INT8 ConvRot Engine for MiniMax-H3 (FL2VA Pruned).

Runs MiniMax-H3 entirely in PyTorch + comfy_kitchen (native SM120 INT8 ConvRot kernels):
  1. Int8ConvRotLinear: native comfy_kitchen.int8_linear(..., convrot=True, convrot_groupsize=256)
  2. encode_prompts_qwen3vl_int8(): streams Qwen3-VL-32B INT8 ConvRot (50 layers, no final norm)
     onto RTX 5090, encodes all prompts, and frees VRAM cleanly.
  3. MiniMaxH3DiT: exact 50-layer pruned rank-8 AdaLN Omni-Transformer (21.0 GB resident on GPU)
     returning raw data-ward velocities (v_video [1,24,T,H,W], v_audio [1,32,2,T_a]) in 1 NFE!
  4. load_minimax_h3_video_vae(): loads minimax_h3_video_vae_fp16.safetensors (5.2 GB) and
     decodes normalized 24-ch video latents into [0, 1] RGB frames.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Optional

import comfy_kitchen as ck
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .prompt_cache import PROMPT_CACHE, hash_text_prompt, hash_vl_prompt


MODEL_ROOT = Path("/mnt/disk2/deflow/models/MiniMax-H3-INT8-ConvRot")
DIT_PATH = MODEL_ROOT / "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
QWEN_PATH = MODEL_ROOT / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VID_VAE_PATH = MODEL_ROOT / "vae/minimax_h3_video_vae_fp16.safetensors"
AUD_VAE_PATH = MODEL_ROOT / "vae/minimax_h3_audio_vae_fp32.safetensors"
TOKENIZER_DIR = MODEL_ROOT / "official_configs/FL2VA/tokenizer"
PROCESSOR_DIR = MODEL_ROOT / "official_configs/FL2VA/processor"
QWEN_CFG_PATH = MODEL_ROOT / "official_configs/FL2VA/text_encoder/config.json"
COMFY_VAE_PY = Path("/mnt/disk2/deflow/third_party/minimax_h3_ref/comfy/vae.py")

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


class Int8ConvRotLinear(nn.Module):
    """Native comfy_kitchen INT8 ConvRot linear layer (zero dequant bloat in VRAM!)."""

    def __init__(self, out_features: int, in_features: int, bias: bool = False, convrot_groupsize: int = 256):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.convrot = True
        self.convrot_groupsize = convrot_groupsize
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor, input_act: Optional[str] = None) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1])
        out = ck.int8_linear(
            x2d,
            self.weight,
            self.weight_scale,
            self.bias,
            x2d.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            input_act=input_act,
        )
        return out.reshape(*orig_shape, self.out_features)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


# ======================== 1. QWEN3-VL-32B INT8 CONVROT TEXT ENCODER ========================

@torch.no_grad()
def encode_prompts_qwen3vl_int8(
    prompts: list[str],
    device: str = "cuda:0",
    qwen_path: Path = QWEN_PATH,
    tokenizer_dir: Path = TOKENIZER_DIR,
    config_path: Path = QWEN_CFG_PATH,
    use_cache: bool = True,
) -> dict[str, torch.Tensor]:
    """Encode raw prompts through Qwen3-VL-32B INT8 ConvRot (50 layers, no final norm) and free VRAM.

    Uses SHA-256 persistent prompt caching: if all prompts hit cache, skips loading Qwen3-VL-32B completely!
    """
    embeds: dict[str, torch.Tensor] = {}
    missing_prompts: list[str] = []
    prompt_hashes: dict[str, str] = {}

    for prompt in dict.fromkeys(prompts):
        dig = hash_text_prompt("qwen3vl_t2va", prompt)
        prompt_hashes[prompt] = dig
        if use_cache:
            hit = PROMPT_CACHE.get("qwen3vl_t2va", dig)
            if hit is not None:
                embeds[prompt] = hit
                continue
        missing_prompts.append(prompt)

    if not missing_prompts:
        print(f"[PromptCache HIT] Reused {len(embeds)} Qwen3-VL-32B T2VA prompt embedding(s) (0.00s, skipped 32B load).", flush=True)
        return {p: embeds[p] for p in prompts}

    from transformers import AutoTokenizer, Qwen3VLTextConfig, Qwen3VLTextModel

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    cfg_raw = json.loads(config_path.read_text())["text_config"]
    cfg_raw["num_hidden_layers"] = 50  # MiniMax-H3 truncated to 50 layers
    cfg = Qwen3VLTextConfig(**cfg_raw)

    print(f"Loading Qwen3-VL-32B INT8 ConvRot (50 layers) onto {device} ({len(missing_prompts)} miss, {len(embeds)} cache hit)...", flush=True)
    with torch.device("meta"):
        text_model = Qwen3VLTextModel(cfg)

    # Swap every layer linear projection to Int8ConvRotLinear on meta, then materialize from safetensors
    proj_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    with safe_open(str(qwen_path), framework="pt", device="cpu") as f:
        # Allocate embed_tokens on GPU
        emb_w = f.get_tensor("model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        text_model.embed_tokens = nn.Embedding.from_pretrained(emb_w, freeze=True)

        # Rotary inv_freq buffer on GPU
        text_model.rotary_emb = text_model.rotary_emb.__class__(config=cfg, device=device)
        # Identity final norm (MiniMax-H3 uses unnormalized layer-50 hidden states!)
        text_model.norm = nn.Identity()

        for i in range(50):
            layer = text_model.layers[i]
            p_pfx = f"model.layers.{i}"

            # Norms (bf16)
            for nname, attr in [("input_layernorm", layer.input_layernorm), ("post_attention_layernorm", layer.post_attention_layernorm)]:
                w = f.get_tensor(f"{p_pfx}.{nname}.weight").to(device=device, dtype=torch.bfloat16)
                setattr(layer, nname, RMSNorm(w.shape[0], eps=cfg.rms_norm_eps, dtype=torch.bfloat16).to(device))
                getattr(layer, nname).weight.copy_(w)

            # Attention Q/K norms
            for qk in ("q_norm", "k_norm"):
                k_name = f"{p_pfx}.self_attn.{qk}.weight"
                if k_name in f.keys():
                    w = f.get_tensor(k_name).to(device=device, dtype=torch.bfloat16)
                    mod = RMSNorm(w.shape[0], eps=cfg.rms_norm_eps, dtype=torch.bfloat16).to(device)
                    mod.weight.copy_(w)
                    setattr(layer.self_attn, qk, mod)

            # INT8 ConvRot projections
            for parent_name, parent_mod, pnames in [
                ("self_attn", layer.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]),
                ("mlp", layer.mlp, ["gate_proj", "up_proj", "down_proj"]),
            ]:
                for pname in pnames:
                    k_base = f"{p_pfx}.{parent_name}.{pname}"
                    qw = f.get_tensor(f"{k_base}.weight").to(device=device)
                    qs = f.get_tensor(f"{k_base}.weight_scale").to(device=device, dtype=torch.float32)
                    lin = Int8ConvRotLinear(qw.shape[0], qw.shape[1], bias=False, convrot_groupsize=256).to(device)
                    lin.weight.copy_(qw)
                    lin.weight_scale.copy_(qs)
                    setattr(parent_mod, pname, lin)

    text_model.eval()
    for prompt in missing_prompts:
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        out = text_model(input_ids=ids, use_cache=False, return_dict=True)
        emb_cpu = out.last_hidden_state.detach().cpu().to(torch.bfloat16)
        embeds[prompt] = emb_cpu
        if use_cache:
            PROMPT_CACHE.put("qwen3vl_t2va", prompt_hashes[prompt], emb_cpu)
    print(f"Encoded {len(missing_prompts)} new prompt(s) via Qwen3-VL-32B INT8 ConvRot (hidden={embeds[missing_prompts[0]].shape}).", flush=True)

    del text_model
    gc.collect()
    torch.cuda.empty_cache()
    return {p: embeds[p] for p in prompts}


@torch.no_grad()
def encode_fl2va_qwen3vl_int8(
    items: list[tuple[str, str, object]],  # list of (key, prompt_str, PIL.Image)
    device: str = "cuda:0",
    qwen_path: Path = QWEN_PATH,
    processor_dir: Path = PROCESSOR_DIR,
    config_path: Path = QWEN_CFG_PATH,
    use_cache: bool = True,
) -> dict[str, dict]:
    """Encode FL2VA (Image + Prompt) items through Qwen3-VL-32B Vision (bf16) + 50-layer INT8 ConvRot LM.

    Follows exact MiniMax-H3 FL2VA presentation:
      "<Picture 1>: " (tag=1 text) + <|vision_start|> <|image_pad|>*N <|vision_end|> (tag=0 video) + prompt (tag=1 text).
    Uses SHA-256 (prompt + RGB image) persistent cache: if all items hit cache, skips loading Qwen3-VL-32B completely!
    Returns {key: {"embeds": [1, L, 5120] bf16 CPU, "token_tags": [L] long CPU}}.
    """
    results: dict[str, dict] = {}
    missing_items: list[tuple[str, str, object, str]] = []
    for key, prompt, pil_img in items:
        dig = hash_vl_prompt("qwen3vl_fl2va", prompt, pil_img)
        if use_cache:
            hit = PROMPT_CACHE.get("qwen3vl_fl2va", dig)
            if hit is not None:
                results[key] = hit
                continue
        missing_items.append((key, prompt, pil_img, dig))

    if not missing_items:
        print(f"[PromptCache HIT] Reused {len(results)} Qwen3-VL-32B FL2VA (Image+Prompt) embedding(s) (0.00s, skipped 32B VL load).", flush=True)
        return results

    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLModel

    processor = AutoProcessor.from_pretrained(str(processor_dir))
    tok = processor.tokenizer

    cfg_raw = json.loads(config_path.read_text())
    cfg_raw["text_config"]["num_hidden_layers"] = 50
    cfg = Qwen3VLConfig(**cfg_raw)

    print(f"Loading Qwen3-VL-32B Vision (bf16) + 50-layer INT8 ConvRot LM onto {device} ({len(missing_items)} miss, {len(results)} cache hit)...", flush=True)
    with torch.device("meta"):
        vl_model = Qwen3VLModel(cfg)

    with safe_open(str(qwen_path), framework="pt", device="cpu") as f:
        # 1. Materialize 351 visual tower tensors (pure bf16, ~1.2 GB)
        vl_model.visual.to_empty(device=device)
        # Re-init non-persistent visual rotary buffer
        if hasattr(vl_model.visual, "rotary_pos_emb"):
            rcls = vl_model.visual.rotary_pos_emb.__class__
            head_dim = cfg.vision_config.hidden_size // cfg.vision_config.num_heads
            vl_model.visual.rotary_pos_emb = rcls(head_dim // 2).to(device)
        vis_sd = {}
        for k in vl_model.visual.state_dict().keys():
            vis_sd[k] = f.get_tensor(f"visual.{k}").to(device=device, dtype=torch.bfloat16)
        vl_model.visual.load_state_dict(vis_sd, strict=True, assign=True)
        vl_model.visual.to(device=device, dtype=torch.bfloat16)

        # 2. Materialize 50-layer INT8 ConvRot language_model (no final norm!)
        lm = vl_model.language_model
        emb_w = f.get_tensor("model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        lm.embed_tokens = nn.Embedding.from_pretrained(emb_w, freeze=True)
        lm.rotary_emb = lm.rotary_emb.__class__(config=cfg.text_config, device=device)
        lm.norm = nn.Identity()

        for i in range(50):
            layer = lm.layers[i]
            p_pfx = f"model.layers.{i}"
            for nname in ("input_layernorm", "post_attention_layernorm"):
                w = f.get_tensor(f"{p_pfx}.{nname}.weight").to(device=device, dtype=torch.bfloat16)
                mod = RMSNorm(w.shape[0], eps=cfg.text_config.rms_norm_eps, dtype=torch.bfloat16).to(device)
                mod.weight.copy_(w)
                setattr(layer, nname, mod)
            for qk in ("q_norm", "k_norm"):
                k_name = f"{p_pfx}.self_attn.{qk}.weight"
                if k_name in f.keys():
                    w = f.get_tensor(k_name).to(device=device, dtype=torch.bfloat16)
                    mod = RMSNorm(w.shape[0], eps=cfg.text_config.rms_norm_eps, dtype=torch.bfloat16).to(device)
                    mod.weight.copy_(w)
                    setattr(layer.self_attn, qk, mod)
            for parent_name, parent_mod, pnames in [
                ("self_attn", layer.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]),
                ("mlp", layer.mlp, ["gate_proj", "up_proj", "down_proj"]),
            ]:
                for pname in pnames:
                    k_base = f"{p_pfx}.{parent_name}.{pname}"
                    qw = f.get_tensor(f"{k_base}.weight").to(device=device)
                    qs = f.get_tensor(f"{k_base}.weight_scale").to(device=device, dtype=torch.float32)
                    lin = Int8ConvRotLinear(qw.shape[0], qw.shape[1], bias=False, convrot_groupsize=256).to(device)
                    lin.weight.copy_(qw)
                    lin.weight_scale.copy_(qs)
                    setattr(parent_mod, pname, lin)

    vl_model.eval()
    text_tag, video_tag = 1, 0
    vis_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
    img_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    vis_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
    merge_size = processor.image_processor.merge_size ** 2

    for key, prompt, pil_img, dig in missing_items:
        vision = processor.image_processor(images=[pil_img.convert("RGB")], return_tensors="pt")
        num_img_tokens = int(vision["image_grid_thw"][0].prod().item()) // merge_size
        image_grid_thw = vision["image_grid_thw"].to(device)
        pixel_values = vision["pixel_values"].to(device=device, dtype=torch.bfloat16)

        label_ids = tok("<Picture 1>: ", add_special_tokens=False)["input_ids"]
        vision_ids = [vis_start_id] + [img_pad_id] * num_img_tokens + [vis_end_id]
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]

        token_ids = label_ids + vision_ids + prompt_ids
        token_tags = [text_tag] * len(label_ids) + [video_tag] * len(vision_ids) + [text_tag] * len(prompt_ids)

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_ids)
        mm_kwargs = {}
        if hasattr(processor, "create_mm_token_type_ids"):
            mm_kwargs["mm_token_type_ids"] = torch.tensor(
                processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device
            )
        out = vl_model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=False,
            **mm_kwargs,
        )
        rec = {
            "embeds": out.last_hidden_state.detach().cpu().to(torch.bfloat16),
            "token_tags": torch.tensor(token_tags, dtype=torch.long),
        }
        results[key] = rec
        if use_cache:
            PROMPT_CACHE.put("qwen3vl_fl2va", dig, rec)
        print(f"  [FL2VA Qwen3-VL] Encoded '{key}': tokens={len(token_ids)} (vision={len(vision_ids)})", flush=True)

    del vl_model
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ======================== 2. MINIMAX-H3 PRUNED INT8 CONVROT DIT ========================

def time_shift_sigma(sigma: float | torch.Tensor, from_shift: float, to_shift: float):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def patchify_video(latent: torch.Tensor, patch_size=(1, 2, 2)) -> torch.Tensor:
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows: torch.Tensor, t: int, h: int, w: int, c: int = 24, patch_size=(1, 2, 2)) -> torch.Tensor:
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    # [1, 32, 2, T_a] -> [2*T_a, 32]
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows: torch.Tensor, ch: int = 2) -> torch.Tensor:
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h: int, w: int):
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_grid(n: int, origin: float) -> torch.Tensor:
    spans = torch.tensor([FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)], dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _build_t2va_layout(text_len: int, latent_t: int, lat_h: int, lat_w: int, audio_t: int):
    frame, w_grid = _frame_grid(lat_h, lat_w)
    w_low, w_high = float(w_grid[0]), float(w_grid[-1])
    cursor = float(text_len)

    g_txt = torch.zeros(text_len, 3, dtype=torch.float64)
    g_txt[:, 0] = torch.arange(text_len, dtype=torch.float64)

    g_aud = torch.zeros(audio_t * 2, 3, dtype=torch.float64)
    g_aud[:, 0] = (cursor + torch.arange(audio_t, dtype=torch.float64)).repeat(2)
    g_aud[:audio_t, 2] = w_low
    g_aud[audio_t:, 2] = w_high

    g_vid = torch.empty(latent_t, frame.shape[0], 3, dtype=torch.float64)
    g_vid[:, :, 0] = _video_t_grid(latent_t, cursor)[:, None]
    g_vid[:, :, 1:] = frame[None]
    g_vid = g_vid.reshape(-1, 3)

    pos = torch.cat([g_txt, g_aud, g_vid], dim=0)
    n_aud = audio_t * 2
    n_vid = latent_t * frame.shape[0]
    segs = [
        (0, text_len, "text"),
        (text_len, text_len + n_aud, "audio"),
        (text_len + n_aud, text_len + n_aud + n_vid, "video"),
    ]
    return pos, segs


def _build_fl2va_layout(
    text_token_tags: torch.Tensor,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    audio_t: int,
):
    """Exact MiniMax-H3 FL2VA packed sequence layout: [text(+vision) | first-frame anchor | target audio | target video]."""
    frame, w_grid = _frame_grid(lat_h, lat_w)
    w_low, w_high = float(w_grid[0]), float(w_grid[-1])
    text_len = int(text_token_tags.shape[0])
    rows_per_frame = frame.shape[0]
    cursor = float(text_len)

    g_txt = torch.zeros(text_len, 3, dtype=torch.float64)
    g_txt[:, 0] = torch.arange(text_len, dtype=torch.float64)

    # First-frame keyframe anchor sits at anchor_time = float(text_len)
    g_cond = torch.empty(rows_per_frame, 3, dtype=torch.float64)
    g_cond[:, 0] = cursor
    g_cond[:, 1:] = frame

    g_aud = torch.zeros(audio_t * 2, 3, dtype=torch.float64)
    g_aud[:, 0] = (cursor + torch.arange(audio_t, dtype=torch.float64)).repeat(2)
    g_aud[:audio_t, 2] = w_low
    g_aud[audio_t:, 2] = w_high

    g_vid = torch.empty(latent_t, rows_per_frame, 3, dtype=torch.float64)
    g_vid[:, :, 0] = _video_t_grid(latent_t, cursor)[:, None]
    g_vid[:, :, 1:] = frame[None]
    g_vid = g_vid.reshape(-1, 3)

    pos = torch.cat([g_txt, g_cond, g_aud, g_vid], dim=0)
    cond_a, cond_b = text_len, text_len + rows_per_frame
    aud_a, aud_b = cond_b, cond_b + audio_t * 2
    vid_a, vid_b = aud_b, aud_b + latent_t * rows_per_frame

    # Group contiguous text/vision spans in text_token_tags
    tags_list = text_token_tags.tolist()
    txt_spans = []
    s = 0
    while s < text_len:
        e = s + 1
        while e < text_len and tags_list[e] == tags_list[s]:
            e += 1
        txt_spans.append((s, e, int(tags_list[s])))
        s = e

    return pos, txt_spans, (cond_a, cond_b), (aud_a, aud_b), (vid_a, vid_b)


def _rope_rotation_table(angles: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    half = angles.shape[-1] // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    return torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2).to(dtype)


class _H3Attn(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, eps: float, quantized: bool):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        if quantized:
            self.qkv_proj = Int8ConvRotLinear(inner * 3, hidden, bias=False)
            self.out_proj = Int8ConvRotLinear(hidden, inner, bias=False)
        else:
            self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False, dtype=torch.bfloat16)
            self.out_proj = nn.Linear(inner, hidden, bias=False, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

    def forward(self, x: torch.Tensor, rope_freqs: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            rot = rope_freqs.shape[-3] * 2
            ck.rms_rope_split_half_(q, k, rope_freqs, self.q_norm.weight, self.k_norm.weight, epsilon=self.q_norm.eps, rot_dim=rot)
            q, k = q[0], k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        # [1, heads, S, head_dim] for Flash/SDPA
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
        )[0].transpose(0, 1).reshape(s, self.heads * self.head_dim)
        return self.out_proj(out)


class _H3MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, quantized: bool):
        super().__init__()
        self.quantized = quantized
        if quantized:
            self.fc1 = Int8ConvRotLinear(ffn * 2, hidden, bias=False)
            self.fc2 = Int8ConvRotLinear(hidden, ffn, bias=False)
        else:
            self.fc1 = nn.Linear(hidden, ffn * 2, bias=False, dtype=torch.bfloat16)
            self.fc2 = nn.Linear(ffn, hidden, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        if self.quantized:
            return self.fc2(h, input_act="swiglu")
        a, b = h.chunk(2, dim=-1)
        return self.fc2(F.silu(a) * b)


class _H3RefinerBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, ffn: int, eps: float):
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps=eps)
        self.norm2 = RMSNorm(hidden, eps=eps)
        self.attn = _H3Attn(hidden, heads, head_dim, eps, quantized=False)
        self.mlp = _H3MLP(hidden, ffn, quantized=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.norm1(x)).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class _H3DiTBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, ffn: int, t_dim: int, eps: float):
        super().__init__()
        self.hidden = hidden
        self.norm1 = RMSNorm(hidden, eps=eps)
        self.norm2 = RMSNorm(hidden, eps=eps)
        self.attn = _H3Attn(hidden, heads, head_dim, eps, quantized=True)
        self.mlp = _H3MLP(hidden, ffn, quantized=True)
        self.adaln_linear = nn.Linear(t_dim, 6 * 3 * hidden, bias=True, dtype=torch.float32)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, mod_segs: list, rope_freqs: torch.Tensor) -> torch.Tensor:
        mods = self.adaln_linear(t_emb).view(t_emb.shape[0] * 3, 6 * self.hidden).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods

        h = self.norm1(x)
        for a, b, row in mod_segs:
            h[a:b].mul_(1.0 + scale_msa[row].to(h.dtype)).add_(shift_msa[row].to(h.dtype))
        attn_out = self.attn(h, rope_freqs=rope_freqs)
        for a, b, row in mod_segs:
            x[a:b].addcmul_(attn_out[a:b], gate_msa[row].to(x.dtype))

        h = self.norm2(x)
        for a, b, row in mod_segs:
            h[a:b].mul_(1.0 + scale_mlp[row].to(h.dtype)).add_(shift_mlp[row].to(h.dtype))
        mlp_out = self.mlp(h)
        for a, b, row in mod_segs:
            x[a:b].addcmul_(mlp_out[a:b], gate_mlp[row].to(x.dtype))
        return x


class MiniMaxH3DiT(nn.Module):
    """Exact 50-layer MiniMax-H3 FL2VA Pruned INT8 ConvRot Omni-Transformer."""

    def __init__(self):
        super().__init__()
        self.hidden_size = 5376
        self.latents_dim = 24
        self.audio_latents_dim = 32
        self.patch_size = (1, 2, 2)
        self.sigma_shift_video = 12.0
        self.sigma_shift_audio = 3.0

        self.video_patch_proj = nn.Linear(24 * 4, 5376, bias=True, dtype=torch.float32)
        self.audio_patch_proj = nn.Linear(32, 5376, bias=True, dtype=torch.float32)
        self.condition_proj = nn.Linear(5120, 5376, bias=True, dtype=torch.bfloat16)
        self.register_buffer("adaln_t_table", torch.empty(1025, 8, dtype=torch.float32))
        self.register_buffer("rope_inv_freq", torch.empty(16, dtype=torch.float32))

        self.refiner_blocks = nn.ModuleList([_H3RefinerBlock(5376, 56, 128, 14336, 1e-5) for _ in range(2)])
        self.refiner_final_norm = RMSNorm(5376, eps=1e-5)

        self.blocks = nn.ModuleList([_H3DiTBlock(5376, 56, 128, 14336, 8, 1e-5) for _ in range(50)])

        self.final_norm = RMSNorm(5376, eps=1e-5)
        self.final_adaln = nn.Linear(8, 2 * 5376, bias=True, dtype=torch.float32)
        self.video_out = nn.Linear(5376, 24 * 4, bias=True, dtype=torch.float32)
        self.audio_out = nn.Linear(5376, 32, bias=True, dtype=torch.float32)

    @torch.no_grad()
    def refine_text(self, text_embeds: torch.Tensor) -> torch.Tensor:
        x = self.condition_proj(text_embeds[0].to(torch.bfloat16))
        for blk in self.refiner_blocks:
            x = blk(x)
        return self.refiner_final_norm(x).unsqueeze(0)

    def _time_embed(self, unique_t: list[float], device: torch.device) -> torch.Tensor:
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        pos = t_vals.clamp(0.0, 1.0) * (self.adaln_t_table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=self.adaln_t_table.shape[0] - 2)
        return torch.lerp(self.adaln_t_table[i0], self.adaln_t_table[i0 + 1], (pos - i0).unsqueeze(1))

    @torch.no_grad()
    def forward_t2va(
        self,
        video_x: torch.Tensor,
        audio_x: torch.Tensor,
        refined_text: torch.Tensor,
        sigma_v: float,
        sigma_a: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single 1-NFE forward pass returning raw data-ward velocities (v_video, v_audio) in float32.

        Exact convention: x0 = x_t + sigma * v, x_next = x_t + (sigma - sigma_next) * v.
        """
        device = video_x.device
        dtype = torch.bfloat16
        _, _, latent_t, lat_h, lat_w = video_x.shape
        audio_t = audio_x.shape[-1]
        text_len = refined_text.shape[1]

        pos_ids, segs = _build_t2va_layout(text_len, latent_t, lat_h, lat_w, audio_t)
        pos = pos_ids.to(device=device, dtype=torch.float32)
        per_axis = pos.unsqueeze(-1) * self.rope_inv_freq.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        rope_freqs = _rope_rotation_table(torch.cat((half, half), dim=-1), dtype)

        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - sigma_a)
        unique_t = sorted({t_v, t_a})
        t_row = {t: i for i, t in enumerate(unique_t)}
        t_emb = self._time_embed(unique_t, device)

        # SEG_TAG: text=1, video=0, audio=2
        seg_tag = {"text": 1, "video": 0, "audio": 2}
        seg_t = {"text": t_v, "video": t_v, "audio": t_a}
        mod_segs = [(a, b, t_row[seg_t[k]] * 3 + seg_tag[k]) for a, b, k in segs]

        # Pack [text | audio | video]
        vid_emb = self.video_patch_proj(patchify_video(video_x.float(), self.patch_size)).to(dtype)
        aud_emb = self.audio_patch_proj(pack_audio(audio_x.float())).to(dtype)
        h = torch.cat([refined_text[0].to(dtype), aud_emb, vid_emb], dim=0)

        for blk in self.blocks:
            h = blk(h, t_emb, mod_segs, rope_freqs)

        shift_f, scale_f = self.final_adaln(t_emb).view(len(unique_t), 2 * self.hidden_size).chunk(2, dim=-1)
        (_, _, _), (aa, ab, _), (va, vb, _) = segs

        hv = (self.final_norm(h[va:vb]).float() * (1.0 + scale_f[t_row[t_v]]) + shift_f[t_row[t_v]])
        ha = (self.final_norm(h[aa:ab]).float() * (1.0 + scale_f[t_row[t_a]]) + shift_f[t_row[t_a]])

        v_vid = unpatchify_video(self.video_out(hv), latent_t, lat_h // 2, lat_w // 2, 24, self.patch_size)
        v_aud = unpack_audio(self.audio_out(ha), ch=2)
        return v_vid, v_aud

    @torch.no_grad()
    def forward_fl2va(
        self,
        video_x: torch.Tensor,
        audio_x: torch.Tensor,
        refined_text: torch.Tensor,
        text_token_tags: torch.Tensor,
        keyframe_latent_noised: torch.Tensor,
        sigma_v: float,
        sigma_a: float,
        keyframe_noise_aug: float = 0.999,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single 1-NFE FL2VA (First-Frame Image-to-Video + Audio) forward pass.

        keyframe_latent_noised: [1, 24, 1, lat_h, lat_w] anchored at t_cond = max(t_v, keyframe_noise_aug).
        Returns raw data-ward velocities (v_video [1,24,T,H,W], v_audio [1,32,2,T_a]) for the generated rows only.
        """
        device = video_x.device
        dtype = torch.bfloat16
        _, _, latent_t, lat_h, lat_w = video_x.shape
        audio_t = audio_x.shape[-1]

        pos_ids, txt_spans, (ca, cb), (aa, ab), (va, vb) = _build_fl2va_layout(
            text_token_tags, latent_t, lat_h, lat_w, audio_t
        )
        pos = pos_ids.to(device=device, dtype=torch.float32)
        per_axis = pos.unsqueeze(-1) * self.rope_inv_freq.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        rope_freqs = _rope_rotation_table(torch.cat((half, half), dim=-1), dtype)

        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - sigma_a)
        t_c = float(max(t_v, keyframe_noise_aug))
        unique_t = sorted({t_v, t_a, t_c})
        t_row = {t: i for i, t in enumerate(unique_t)}
        t_emb = self._time_embed(unique_t, device)

        # Modality tags: video=0, text=1, audio=2
        mod_segs = []
        for sa, sb, tag in txt_spans:
            mod_segs.append((sa, sb, t_row[t_v] * 3 + tag))
        mod_segs.append((ca, cb, t_row[t_c] * 3 + 0))  # keyframe anchor (video tag=0, pinned at t_c)
        mod_segs.append((aa, ab, t_row[t_a] * 3 + 2))  # target audio
        mod_segs.append((va, vb, t_row[t_v] * 3 + 0))  # target video

        cond_emb = self.video_patch_proj(patchify_video(keyframe_latent_noised.float(), self.patch_size)).to(dtype)
        aud_emb = self.audio_patch_proj(pack_audio(audio_x.float())).to(dtype)
        vid_emb = self.video_patch_proj(patchify_video(video_x.float(), self.patch_size)).to(dtype)
        h = torch.cat([refined_text[0].to(dtype), cond_emb, aud_emb, vid_emb], dim=0)

        for blk in self.blocks:
            h = blk(h, t_emb, mod_segs, rope_freqs)

        shift_f, scale_f = self.final_adaln(t_emb).view(len(unique_t), 2 * self.hidden_size).chunk(2, dim=-1)
        hv = (self.final_norm(h[va:vb]).float() * (1.0 + scale_f[t_row[t_v]]) + shift_f[t_row[t_v]])
        ha = (self.final_norm(h[aa:ab]).float() * (1.0 + scale_f[t_row[t_a]]) + shift_f[t_row[t_a]])

        v_vid = unpatchify_video(self.video_out(hv), latent_t, lat_h // 2, lat_w // 2, 24, self.patch_size)
        v_aud = unpack_audio(self.audio_out(ha), ch=2)
        return v_vid, v_aud


def load_minimax_h3_dit(device: str = "cuda:0", dit_path: Path = DIT_PATH) -> MiniMaxH3DiT:
    print(f"Loading MiniMax-H3 FL2VA Pruned INT8 ConvRot DiT (21.0 GB) onto {device}...", flush=True)
    model = MiniMaxH3DiT().to("meta")
    with safe_open(str(dit_path), framework="pt", device="cpu") as f:
        def load_linear(mod: nn.Linear, pfx: str, target_dtype: torch.dtype):
            w = f.get_tensor(f"{pfx}.weight").to(device=device, dtype=target_dtype)
            b = f.get_tensor(f"{pfx}.bias").to(device=device, dtype=target_dtype) if f"{pfx}.bias" in f.keys() else None
            new_l = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None), dtype=target_dtype, device=device)
            new_l.weight.data.copy_(w)
            if b is not None:
                new_l.bias.data.copy_(b)
            return new_l

        def load_qlinear(pfx: str) -> Int8ConvRotLinear:
            qw = f.get_tensor(f"{pfx}.weight").to(device=device)
            qs = f.get_tensor(f"{pfx}.weight_scale").to(device=device, dtype=torch.float32)
            ql = Int8ConvRotLinear(qw.shape[0], qw.shape[1], bias=False, convrot_groupsize=256).to(device)
            ql.weight.copy_(qw)
            ql.weight_scale.copy_(qs)
            return ql

        def load_rmsnorm(pfx: str, eps: float = 1e-5) -> RMSNorm:
            w = f.get_tensor(f"{pfx}.weight").to(device=device, dtype=torch.bfloat16)
            rn = RMSNorm(w.shape[0], eps=eps, dtype=torch.bfloat16).to(device)
            rn.weight.data.copy_(w)
            return rn

        model = MiniMaxH3DiT.__new__(MiniMaxH3DiT)
        nn.Module.__init__(model)
        model.hidden_size = 5376
        model.latents_dim = 24
        model.audio_latents_dim = 32
        model.patch_size = (1, 2, 2)
        model.sigma_shift_video = 12.0
        model.sigma_shift_audio = 3.0

        model.video_patch_proj = load_linear(None, "video_patch_proj", torch.float32)
        model.audio_patch_proj = load_linear(None, "audio_patch_proj", torch.float32)
        model.condition_proj = load_linear(None, "condition_proj", torch.bfloat16)
        model.register_buffer("adaln_t_table", f.get_tensor("adaln_t_table").to(device=device, dtype=torch.float32))
        model.register_buffer("rope_inv_freq", f.get_tensor("rope.inv_freq").to(device=device, dtype=torch.float32))

        ref_blocks = []
        for i in range(2):
            rb = _H3RefinerBlock.__new__(_H3RefinerBlock)
            nn.Module.__init__(rb)
            rb.norm1 = load_rmsnorm(f"token_refiner.blocks.{i}.norm1")
            rb.norm2 = load_rmsnorm(f"token_refiner.blocks.{i}.norm2")
            at = _H3Attn.__new__(_H3Attn)
            nn.Module.__init__(at)
            at.heads, at.head_dim = 56, 128
            at.qkv_proj = load_linear(None, f"token_refiner.blocks.{i}.attn.qkv_proj", torch.bfloat16)
            at.out_proj = load_linear(None, f"token_refiner.blocks.{i}.attn.out_proj", torch.bfloat16)
            at.q_norm = load_rmsnorm(f"token_refiner.blocks.{i}.attn.q_norm")
            at.k_norm = load_rmsnorm(f"token_refiner.blocks.{i}.attn.k_norm")
            rb.attn = at
            ml = _H3MLP.__new__(_H3MLP)
            nn.Module.__init__(ml)
            ml.quantized = False
            ml.fc1 = load_linear(None, f"token_refiner.blocks.{i}.mlp.fc1", torch.bfloat16)
            ml.fc2 = load_linear(None, f"token_refiner.blocks.{i}.mlp.fc2", torch.bfloat16)
            rb.mlp = ml
            ref_blocks.append(rb)
        model.refiner_blocks = nn.ModuleList(ref_blocks)
        model.refiner_final_norm = load_rmsnorm("token_refiner.final_norm")

        dit_blocks = []
        for i in range(50):
            db = _H3DiTBlock.__new__(_H3DiTBlock)
            nn.Module.__init__(db)
            db.hidden = 5376
            db.norm1 = load_rmsnorm(f"blocks.{i}.norm1")
            db.norm2 = load_rmsnorm(f"blocks.{i}.norm2")
            at = _H3Attn.__new__(_H3Attn)
            nn.Module.__init__(at)
            at.heads, at.head_dim = 56, 128
            at.qkv_proj = load_qlinear(f"blocks.{i}.attn.qkv_proj")
            at.out_proj = load_qlinear(f"blocks.{i}.attn.out_proj")
            at.q_norm = load_rmsnorm(f"blocks.{i}.attn.q_norm")
            at.k_norm = load_rmsnorm(f"blocks.{i}.attn.k_norm")
            db.attn = at
            ml = _H3MLP.__new__(_H3MLP)
            nn.Module.__init__(ml)
            ml.quantized = True
            ml.fc1 = load_qlinear(f"blocks.{i}.mlp.fc1")
            ml.fc2 = load_qlinear(f"blocks.{i}.mlp.fc2")
            db.mlp = ml
            db.adaln_linear = load_linear(None, f"blocks.{i}.adaln_proj.linear", torch.float32)
            dit_blocks.append(db)
        model.blocks = nn.ModuleList(dit_blocks)

        model.final_norm = load_rmsnorm("final_layer.norm")
        model.final_adaln = load_linear(None, "final_layer.adaln_proj.linear", torch.float32)
        model.video_out = load_linear(None, "final_layer.video_out", torch.float32)
        model.audio_out = load_linear(None, "final_layer.audio_out", torch.float32)

    model.eval()
    vram_gb = torch.cuda.memory_allocated(device) / 1e9
    print(f"Loaded MiniMaxH3DiT (50 INT8 ConvRot blocks) | GPU VRAM = {vram_gb:.2f} GB", flush=True)
    return model


# ======================== 3. MINIMAX-H3 VIDEO VAE (FP16) ========================

def _install_comfy_vae_shim():
    """Minimal pure-PyTorch shim so third_party/minimax_h3_ref/comfy/vae.py runs standalone."""
    if "comfy" in sys.modules:
        return
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.get_free_memory = lambda dev=None: 16 * 1024**3
    mm.intermediate_device = lambda: torch.device("cpu")

    ops_mod = types.ModuleType("comfy.ops")
    class _ShimConv3d(nn.Conv3d):
        def forward(self, x, autopad=None):
            if autopad == "causal_zero":
                kt = self.weight.shape[2]
                if x.shape[2] == 1 and kt > 1:
                    w = self.weight[:, :, -1:].to(x.dtype)
                    b = self.bias.to(x.dtype) if self.bias is not None else None
                    return F.conv3d(x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
                x = F.pad(x, (0, 0, 0, 0, kt - 1, 0), mode="constant", value=0.0)
            return super().forward(x)

    class _OpsNamespace:
        Linear = nn.Linear
        Conv2d = nn.Conv2d
        Conv3d = _ShimConv3d
        GroupNorm = nn.GroupNorm
        LayerNorm = nn.LayerNorm
        RMSNorm = nn.RMSNorm
    ops_mod.disable_weight_init = _OpsNamespace
    ops_mod.QuantizedTensor = type("QuantizedTensor", (), {})
    ops_mod._fp16_linear_wanted = lambda *a, **k: False
    def _cast_bw(m, x, offloadable=False, **kw):
        w = m.weight.to(device=x.device, dtype=x.dtype)
        b = m.bias.to(device=x.device, dtype=x.dtype) if m.bias is not None else None
        return (w, b, None) if offloadable else (w, b)
    ops_mod.cast_bias_weight = _cast_bw
    ops_mod.uncast_bias_weight = lambda *a, **k: None
    ops_mod.cast_to_input = lambda t, x: t.to(device=x.device, dtype=x.dtype)
    def _linear_input_act(lin, x, act, act_weight=None, residual=None, residual_scale=None, **kw):
        if act == "rms_norm" and act_weight is not None:
            x = act_weight(x)
        elif act == "swiglu":
            a, b = x.chunk(2, dim=-1)
            x = F.silu(a) * b
        out = lin(x)
        if residual is not None:
            if residual_scale is not None:
                out = torch.addcmul(residual, out, residual_scale.to(out.dtype))
            else:
                out = residual + out
        return out
    ops_mod.linear_input_act = _linear_input_act

    qops = types.ModuleType("comfy.quant_ops")
    qops.ck = ck

    rn_mod = types.ModuleType("comfy.rmsnorm")
    rn_mod.rms_norm = lambda x, weight=None, eps=1e-6: F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype) if weight is not None else None, eps)

    ldm = types.ModuleType("comfy.ldm")
    mods = types.ModuleType("comfy.ldm.modules")
    attn = types.ModuleType("comfy.ldm.modules.attention")
    attn.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = False
    def _opt_attn(q, k, v, heads, mask=None, skip_reshape=False, **kw):
        if not skip_reshape:
            b, s, d = q.shape
            hd = d // heads
            q = q.view(b, s, heads, hd).transpose(1, 2)
            k = k.view(b, -1, heads, hd).transpose(1, 2)
            v = v.view(b, -1, heads, hd).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return out.transpose(1, 2).reshape(b, s, d)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
    attn.optimized_attention = _opt_attn

    comfy.model_management = mm
    comfy.ops = ops_mod
    comfy.quant_ops = qops
    comfy.rmsnorm = rn_mod
    comfy.ldm = ldm
    ldm.modules = mods
    mods.attention = attn

    sys.modules["comfy"] = comfy
    sys.modules["comfy.model_management"] = mm
    sys.modules["comfy.ops"] = ops_mod
    sys.modules["comfy.quant_ops"] = qops
    sys.modules["comfy.rmsnorm"] = rn_mod
    sys.modules["comfy.ldm"] = ldm
    sys.modules["comfy.ldm.modules"] = mods
    sys.modules["comfy.ldm.modules.attention"] = attn


def load_minimax_h3_video_vae(device: str = "cuda:0", vae_path: Path = VID_VAE_PATH):
    _install_comfy_vae_shim()
    spec = importlib.util.spec_from_file_location("minimax_h3_comfy_vae", str(COMFY_VAE_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    vae = mod.MiniMaxH3VideoVAE(encoder=True, decoder=True, tiling=True)
    with safe_open(str(vae_path), framework="pt", device="cpu") as f:
        sd = {k: f.get_tensor(k) for k in f.keys()}
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    print(f"Loaded MiniMaxH3VideoVAE FP16 | missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    vae = vae.to(device=device, dtype=torch.float16).eval()
    return vae, mod.LATENTS_MEAN, mod.LATENTS_STD


@torch.no_grad()
def encode_minimax_h3_keyframe(
    vae,
    pil_img,
    height: int,
    width: int,
    noise_aug: float = 0.999,
    seed: int = 42,
) -> torch.Tensor:
    """Encode a single RGB PIL keyframe into MiniMax-H3's normalized & noise-augmented anchor latent [1, 24, 1, H/16, W/16]."""
    import numpy as np
    from PIL import Image

    dev = next(vae.parameters()).device
    dt = next(vae.parameters()).dtype
    img = pil_img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=dev, dtype=dt)  # [1, 3, 1, H, W]
    z_cond = vae.encode(x).float()  # normalized [1, 24, 1, H/16, W/16]
    # Exact MiniMax-H3 keyframe noise augmentation: scale_noise at t = 0.999 (sigma_cond = 0.001)
    gen = torch.Generator(device=dev).manual_seed(seed)
    eps = torch.randn(z_cond.shape, generator=gen, device=dev, dtype=torch.float32)
    z_noised = noise_aug * z_cond + (1.0 - noise_aug) * eps
    return z_noised


@torch.no_grad()
def decode_minimax_h3_video(vae, z_norm: torch.Tensor, latents_mean: list[float], latents_std: list[float]) -> torch.Tensor:
    """Decode normalized [1, 24, T, H, W] latent -> [1, 3, T_px, H_px, W_px] in [0, 1].

    Note: MiniMaxH3VideoVAE.decode() already denormalizes with latents_mean/std and returns [0, 1] float32!
    """
    dev = next(vae.parameters()).device
    dt = next(vae.parameters()).dtype
    vid = vae.decode(z_norm.to(device=dev, dtype=dt))
    return vid.float().clamp(0.0, 1.0).cpu()
