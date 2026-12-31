"""General image-quality / preference scorers (used as reward terms and as eval metrics)."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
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
    def images(self, images) -> torch.Tensor:
        """How this model sees the pictures: one unit vector each, like ClipEncoder.images."""
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        e = self.model.get_image_features(pixel_values=pixels)
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def __call__(self, images, prompts: List[str]) -> List[float]:
        txt = self.processor(text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        ie, te = self.images(images), self.model.get_text_features(**txt)
        te = te / te.norm(dim=-1, keepdim=True)
        # raw PickScore is logit_scale * cos (~18-23); divide by 100 to keep lambda comparable to other terms
        scores = self.model.logit_scale.exp() * (ie * te).sum(-1) / 100.0
        return scores.float().cpu().tolist()


class AestheticScore:
    """
    LAION's first aesthetic predictor: one linear layer on CLIP ViT-B/16, trained on people's ratings
    of pictures, about 1 (poor) to 10. Weaker than PickScore but small enough for a laptop.
    """

    URL = "https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_16_linear.pth"

    def __init__(self):
        from portrait_fk.rewards.vibe import ClipEncoder

        self.encoder = ClipEncoder("openai/clip-vit-base-patch16")
        self.images = self.encoder.images
        head = torch.hub.load_state_dict_from_url(self.URL, map_location="cpu", weights_only=True)
        self.weight, self.bias = head["weight"][0].float(), head["bias"].float()

    def __call__(self, images, prompts=None) -> List[float]:
        return (self.encoder.images(images).cpu() @ self.weight + self.bias).tolist()


def _image_reward_code():
    """
    Import only ImageReward's scoring network. The package's own __init__ also imports a training
    script and other scorers, whose dependencies clash with ours.
    """
    if "ImageReward.ImageReward" not in sys.modules:
        spec = importlib.util.find_spec("ImageReward")
        if spec is None:
            raise ImportError("The quality judge needs: pip install --no-deps -r requirements-judges.txt")
        root = os.path.dirname(spec.origin)
        for name, folder in (("ImageReward", root), ("ImageReward.models", os.path.join(root, "models"))):
            package = types.ModuleType(name)
            package.__path__ = [folder]
            sys.modules[name] = package
    return importlib.import_module("ImageReward.ImageReward")


class ImageRewardScorer:
    """ImageReward (Xu et al. 2023). Marks quality in the experiment; PickScore is the one that steers."""

    def __init__(self, device: str = None):
        from accelerate import init_empty_weights
        from huggingface_hub import hf_hub_download

        from portrait_fk.device import default_device

        config = hf_hub_download("THUDM/ImageReward", "med_config.json")
        state = torch.load(hf_hub_download("THUDM/ImageReward", "ImageReward.pt"), map_location="cpu", mmap=True, weights_only=True)
        device = device or default_device()
        with init_empty_weights():  # an empty shell that takes over the loaded weights, so the 1.8 GB aren't in memory twice
            model = _image_reward_code().ImageReward(med_config=config, device=device)
        missing = set(model.load_state_dict(state, strict=False, assign=True).missing_keys) & {n for n, _ in model.named_parameters()}
        if missing:  # a half-loaded model would still give plausible-looking scores
            raise RuntimeError(f"ImageReward weights don't fit this version: {len(missing)} tensors missing, e.g. {min(missing)}")
        self.model = model.to(device).eval()

    @torch.no_grad()
    def __call__(self, images, prompts: List[str]) -> List[float]:
        return [float(self.model.score(p, im)) for p, im in zip(prompts, images)]
