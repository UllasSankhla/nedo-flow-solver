"""Persistent SHA-256 Prompt & Vision-Language Embedding Cache.

Avoids reloading multi-gigabyte VL / text encoders (Qwen3-VL-32B INT8, UMT5-XXL) when the
text prompt (and input image, for FL2VA I2V) hash has not changed across runs or restarts.

Storage layout:
  /mnt/disk2/deflow/cache/prompt_embeds/<namespace>_<sha256[:24]>.pt
Atomic writes (.tmp -> rename) + in-memory LRU cache (~2 ms disk hit, <0.1 ms RAM hit).
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import torch

DEFAULT_CACHE_DIR = Path("/mnt/disk2/deflow/cache/prompt_embeds")


def hash_text_prompt(namespace: str, prompt: str, extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(namespace.encode("utf-8"))
    h.update(b"|v1|")
    h.update(prompt.encode("utf-8"))
    if extra:
        h.update(b"|")
        h.update(extra.encode("utf-8"))
    return h.hexdigest()


def hash_vl_prompt(namespace: str, prompt: str, pil_img: Any, extra: str = "") -> str:
    rgb = pil_img.convert("RGB")
    w, h_px = rgb.size
    h = hashlib.sha256()
    h.update(namespace.encode("utf-8"))
    h.update(b"|vl_v1|")
    h.update(prompt.encode("utf-8"))
    h.update(f"|img:{w}x{h_px}|".encode("utf-8"))
    h.update(rgb.tobytes())
    if extra:
        h.update(b"|")
        h.update(extra.encode("utf-8"))
    return h.hexdigest()


class PersistentPromptCache:
    """Two-tier (in-memory LRU + atomic disk .pt) SHA-256 cache for text/VL embeddings."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR, max_ram_items: int = 128):
        self.cache_dir = Path(cache_dir)
        self.max_ram_items = max_ram_items
        self._ram: OrderedDict[str, Any] = OrderedDict()

    def _path_for(self, namespace: str, digest: str) -> Path:
        safe_ns = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in namespace)
        return self.cache_dir / f"{safe_ns}_{digest[:24]}.pt"

    def get(self, namespace: str, digest: str) -> Optional[Any]:
        key = f"{namespace}:{digest}"
        if key in self._ram:
            self._ram.move_to_end(key)
            return self._ram[key]

        p = self._path_for(namespace, digest)
        if not p.exists():
            return None
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
            self._put_ram(key, obj)
            return obj
        except Exception:
            # Corrupted partial file: ignore & let caller recompute
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def put(self, namespace: str, digest: str, obj: Any) -> Path:
        key = f"{namespace}:{digest}"
        self._put_ram(key, obj)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        p = self._path_for(namespace, digest)
        tmp = p.with_suffix(f".tmp.{os.getpid()}")
        torch.save(obj, tmp)
        os.replace(tmp, p)
        return p

    def _put_ram(self, key: str, obj: Any) -> None:
        self._ram[key] = obj
        self._ram.move_to_end(key)
        while len(self._ram) > self.max_ram_items:
            self._ram.popitem(last=False)


# Shared process-wide cache instance
PROMPT_CACHE = PersistentPromptCache()
