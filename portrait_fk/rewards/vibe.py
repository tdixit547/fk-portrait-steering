"""
CLIP image/text encoder, and a reward for matching a text description of a "vibe".

Don't use VibeTextReward as a lighting judge: see lighting.py for what went wrong. It is kept
for looks that can't be read off the pixels, such as "film noir" or "90s snapshot".
"""

from __future__ import annotations

from typing import List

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
