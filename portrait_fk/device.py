"""
Device/dtype defaults: CUDA + fp16 when available, else CPU + fp32.
Set PORTRAIT_FK_CPU_DTYPE=bfloat16 to halve memory on low-RAM machines.
"""

from __future__ import annotations

import os
from typing import Optional

import torch


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_dtype(device: Optional[str] = None) -> torch.dtype:
    if (device or default_device()).startswith("cuda"):
        return torch.float16
    return getattr(torch, os.environ.get("PORTRAIT_FK_CPU_DTYPE", "float32"))
