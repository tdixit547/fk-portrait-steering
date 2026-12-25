"""
Evaluation metrics for a set of final images from one run.

Circularity warning: if a metric uses the same model as a reward term, steering
will look better than it is (reward hacking). Identity is evaluated with FaceNet
(VGGFace2) while steering and conditioning use ArcFace. FaceNet cosine values are
on a different scale from ArcFace ones. Vibe/diversity use CLIP ViT-B/16 here vs
ViT-L/14 in the reward, and `quality_metric` should be "ImageReward" (or HPS)
whenever the PickScore quality term is part of the steering reward.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from portrait_fk.tracing import lineage_roots


class Evaluator:
    def __init__(
        self,
        *,
        reference_face=None,
        vibe_text: Optional[str] = None,
        identity_model: str = "facenet",
        clip_model: str = "openai/clip-vit-base-patch16",
        quality_metric: Optional[str] = "PickScore",
        device: str = None,
    ):
        from portrait_fk import rewards as registry
        from portrait_fk.rewards.diversity import pairwise_mean_similarity
        from portrait_fk.rewards.vibe import ClipEncoder, VibeTextReward

        self._pairwise = pairwise_mean_similarity
        self.clip = ClipEncoder(clip_model, device=device)
        self.quality_name = quality_metric.lower() if quality_metric else None
        self.quality = registry.get(quality_metric) if quality_metric else None  # cached across instances
        self.vibe = VibeTextReward(vibe_text, encoder=self.clip) if vibe_text else None
        self.identity = None
        if reference_face is not None:
            from portrait_fk.rewards.identity import IdentityReward

            self.identity = IdentityReward(reference_face, model_name=identity_model, no_face_score=float("nan"))

    def __call__(
        self, images, prompt: str, trace: Optional[dict] = None, select_idx: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Population metrics over all N images (`*_mean`) plus metrics of the single
        image a user would be shown (`selected_*`, chosen by the steering reward;
        for the unsteered baseline this is exactly best-of-N).
        """
        prompts = [prompt] * len(images)
        per_image: Dict[str, np.ndarray] = {}
        if self.quality is not None:
            per_image[self.quality_name] = np.array(self.quality(images, prompts))
        m: Dict[str, float] = {}

        if self.identity is not None:
            per_image["identity"] = np.array(self.identity(images))
            m["face_detect_rate"] = float(np.mean(self.identity.last_face_found))
        if self.vibe is not None:
            per_image["vibe"] = np.array(self.vibe(images))

        for k, v in per_image.items():
            m[f"{k}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            if select_idx is not None:
                m[f"selected_{k}"] = float(v[select_idx])

        emb = self.clip.images(images)
        # mean pairwise CLIP cosine similarity: higher = more mode collapse
        m["clip_pairwise_sim"] = float(self._pairwise(emb).mean().item())

        if trace is not None:
            roots = lineage_roots(trace)
            m["unique_lineages"] = float(len(set(roots))) if roots else float(len(images))
            m["num_resamples"] = float(sum(s["resampled"] for s in trace["steps"]))
            m["wall_seconds"] = float(trace["meta"].get("wall_seconds", np.nan))
        return m


POPULATION_TERMS = ("diversity",)


def select_best(components: Dict[str, List[float]], weights: Dict[str, float]) -> int:
    """
    Index of the image a user would be shown. Every method is judged by the same
    rule: the weighted per-image terms, excluding population terms such as
    diversity, whose value depends on which method produced the other images.
    """
    terms = [k for k in components if k not in POPULATION_TERMS]
    return int(np.argmax(sum(weights[k] * np.asarray(components[k]) for k in terms)))
