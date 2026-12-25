"""General image-quality / preference scorers (used as reward terms and as eval metrics)."""

from __future__ import annotations

from typing import List

import torch


class PickScore:
    """PickScore (Kirstain et al. 2023), a CLIP-H model fine-tuned on Pick-a-Pic preferences."""

    def __init__(self, device: str = None):
        from transformers import AutoModel, AutoProcessor

        from portrait_fk.device import default_device, default_dtype

        self.device = device = device or default_device()
        self.dtype = default_dtype(device)
        self.processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1", torch_dtype=self.dtype).eval().to(device)

    @torch.no_grad()
    def __call__(self, images, prompts: List[str]) -> List[float]:
        img = self.processor(images=images, return_tensors="pt").to(self.device)
        txt = self.processor(text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        ie = self.model.get_image_features(pixel_values=img["pixel_values"].to(self.dtype))
        te = self.model.get_text_features(**txt)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = te / te.norm(dim=-1, keepdim=True)
        # raw PickScore is logit_scale * cos (~18-23); divide by 100 to keep lambda comparable to other terms
        scores = self.model.logit_scale.exp() * (ie * te).sum(-1) / 100.0
        return scores.float().cpu().tolist()


class ImageRewardScorer:
    """ImageReward (Xu et al. 2023). Optional: `pip install image-reward` (pins old transformers APIs)."""

    def __init__(self, device: str = None):
        import ImageReward as RM

        from portrait_fk.device import default_device

        self.model = RM.load("ImageReward-v1.0", device=device or default_device())

    @torch.no_grad()
    def __call__(self, images, prompts: List[str]) -> List[float]:
        return [float(self.model.score(p, im)) for p, im in zip(prompts, images)]
