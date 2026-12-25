"""
Lighting / colour "vibe" alignment. Two independent signals:

  - VibeTextReward:   CLIP similarity to a text description ("warm golden-hour rim light").
  - PaletteReward:    distance between LAB colour statistics and a reference image.
                      Non-differentiable on purpose; FK doesn't need gradients.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch


class ClipEncoder:
    _cache = {}

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", device: str = None):
        from transformers import CLIPModel, CLIPProcessor

        from portrait_fk.device import default_device, default_dtype

        device = device or default_device()
        if model_id not in ClipEncoder._cache:
            model = CLIPModel.from_pretrained(model_id, torch_dtype=default_dtype(device)).eval().to(device)
            ClipEncoder._cache[model_id] = (model, CLIPProcessor.from_pretrained(model_id))
        self.model, self.processor = ClipEncoder._cache[model_id]
        self.device, self.dtype = device, self.model.dtype

    @torch.no_grad()
    def images(self, images) -> torch.Tensor:
        px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        e = self.model.get_image_features(pixel_values=px).float()
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def texts(self, texts: List[str]) -> torch.Tensor:
        t = self.processor(text=texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        e = self.model.get_text_features(**t).float()
        return e / e.norm(dim=-1, keepdim=True)


class VibeTextReward:
    """
    CLIP(image, vibe_text) - CLIP(image, neutral_text). Subtracting a neutral
    baseline removes the "it's a portrait" component that every image shares, so
    the reward varies with lighting/mood rather than content.
    """

    def __init__(self, vibe_text: str, neutral_text: str = "a portrait photo", encoder: ClipEncoder = None):
        self.enc = encoder or ClipEncoder()
        self.t = self.enc.texts([vibe_text, neutral_text])

    def __call__(self, images, prompts=None) -> List[float]:
        e = self.enc.images(images)
        sims = e @ self.t.T  # (N, 2)
        return ((sims[:, 0] - sims[:, 1]) * 10.0).cpu().tolist()  # typically -1.6 to 0; only differences between particles matter


def _lab_stats(pil_image, size: int = 128) -> np.ndarray:
    from skimage.color import rgb2lab

    rgb = np.asarray(pil_image.convert("RGB").resize((size, size))) / 255.0
    lab = rgb2lab(rgb).reshape(-1, 3)
    return np.concatenate([lab.mean(0), lab.std(0)])


class PaletteReward:
    """exp(-d / scale), where d = distance between LAB mean/std vectors (Reinhard colour-transfer stats)."""

    def __init__(self, reference_image, scale: float = 25.0):
        self.ref = _lab_stats(reference_image)
        self.scale = scale

    def __call__(self, images, prompts=None) -> List[float]:
        return [float(np.exp(-np.linalg.norm(_lab_stats(im) - self.ref) / self.scale)) for im in images]
