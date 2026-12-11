"""Compatibility shim so diffusers 0.35.1 works cleanly with PyTorch 2.11 + transformers 5.x."""

from __future__ import annotations

import ctypes
import os
import sys


def apply_diffusers_compat() -> None:
    """Disable broken optional C++/LoRA extensions (using PyTorch 2.11 native SDPA instead)."""
    nvrtc_so = "/home/ullas/.local/lib/python3.10/site-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0"
    if os.path.exists(nvrtc_so):
        try:
            ctypes.CDLL(nvrtc_so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
    for mod in ("torchao", "peft", "bitsandbytes", "xformers"):
        if mod not in sys.modules:
            sys.modules[mod] = None  # type: ignore[assignment]

    import transformers.utils as tu

    if not hasattr(tu, "FLAX_WEIGHTS_NAME"):
        tu.FLAX_WEIGHTS_NAME = "flax_model.msgpack"
