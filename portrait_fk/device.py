"""Device/dtype defaults: CUDA + fp16 when available, else CPU + fp32 (fp16 matmuls are slow or unsupported on CPU)."""

from __future__ import annotations

from typing import Optional

import torch


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_dtype(device: Optional[str] = None) -> torch.dtype:
    return torch.float16 if (device or default_device()).startswith("cuda") else torch.float32
