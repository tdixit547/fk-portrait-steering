"""
Personalised preference reward (stretch goal).

Target: "Learning User Preferences for Image Generation Model" (arXiv:2508.08220),
repo Mowenyii/learn-user-pref, trained on per-user Pick-a-Pic v2 histories.

TODO once the repo is vendored into third_party/learn-user-pref:
  1. Load their scorer + checkpoint.
  2. Build the user-conditioning input from a user's liked/disliked history.
  3. Return one scalar per image, scaled to roughly [-1, 1].

Until then, `PickScoreUserProxy` gives a cheap stand-in: PickScore similarity to
the mean embedding of images the user liked minus images they disliked.
"""

from __future__ import annotations

from typing import List

import torch


class LearnUserPrefReward:
    def __init__(self, user_history, checkpoint_path: str):
        raise NotImplementedError("Vendor Mowenyii/learn-user-pref and implement loading here.")

    def __call__(self, images, prompts=None) -> List[float]:
        raise NotImplementedError


class PickScoreUserProxy:
    """cos(image, mean(liked)) - cos(image, mean(disliked)) in PickScore's image space."""

    def __init__(self, liked_images, disliked_images=(), device: str = "cuda"):
        from .quality import PickScore

        self.ps = PickScore(device)
        self.device = device
        self.direction = self._mean(liked_images)
        if disliked_images:
            self.direction = self.direction - self._mean(disliked_images)
        self.direction = self.direction / self.direction.norm()

    @torch.no_grad()
    def _embed(self, images) -> torch.Tensor:
        px = self.ps.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device).half()
        e = self.ps.model.get_image_features(pixel_values=px).float()
        return e / e.norm(dim=-1, keepdim=True)

    def _mean(self, images) -> torch.Tensor:
        return self._embed(images).mean(0)

    def __call__(self, images, prompts=None) -> List[float]:
        return ((self._embed(images) @ self.direction) * 5.0).cpu().tolist()
