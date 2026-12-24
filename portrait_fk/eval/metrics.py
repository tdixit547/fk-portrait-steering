"""
Evaluation metrics for a set of final images from one run.

Circularity warning: if a metric uses the same model as a reward term, steering
will look better than it is (reward hacking). Identity is evaluated with a
different insightface model than the one used for steering/conditioning
(buffalo_s vs buffalo_l). That's a different architecture but the same training
data, so for publishable numbers swap in a truly independent face model
(e.g. AdaFace or FaceNet). Likewise vibe/diversity use CLIP ViT-B/16 here vs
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
        identity_model: str = "buffalo_s",
        clip_model: str = "openai/clip-vit-base-patch16",
        quality_metric: str = "PickScore",
        device: str = "cuda",
    ):
        from portrait_fk import rewards as registry
        from portrait_fk.rewards.diversity import pairwise_mean_similarity
        from portrait_fk.rewards.vibe import ClipEncoder, VibeTextReward

        self._pairwise = pairwise_mean_similarity
        self.clip = ClipEncoder(clip_model, device=device)
        self.quality_name = quality_metric.lower()
        self.quality = registry.get(quality_metric)  # cached across Evaluator instances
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
        per_image: Dict[str, np.ndarray] = {self.quality_name: np.array(self.quality(images, prompts))}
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


def best_of_n(final_scores: Dict[str, List[float]], key: str = "reward") -> int:
    """Index of the best final image by a score; used for the best-of-N baseline."""
    return int(np.argmax(final_scores[key]))
