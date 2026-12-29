"""
Independent judges, and how the delivered image is chosen.

If the models that steer also hand out the marks, steering looks better than it is. So:

                 steers with               is marked by
    likeness     ArcFace                   FaceNet (other architecture, data and face detector)
    quality      PickScore                 ImageReward (other architecture and preference data)
    lighting     light meter               the same light meter: it is a measurement, not a learned
                                           judge that could be fooled

On a laptop the small "Aesthetic" model steers in place of PickScore, which wouldn't fit.
"""

from __future__ import annotations

from math import comb
from typing import Dict, List, Optional

import numpy as np

POPULATION_TERMS = ("diversity",)


class Judges:
    """Marks every image of a run: {"identity", "lighting", "quality", "face_found", "similarity"} -> one value per image."""

    def __init__(self, reference_face, light: Dict[str, float], quality: Optional[str] = "ImageReward"):
        from portrait_fk import rewards as registry
        from portrait_fk.rewards.diversity import pairwise_mean_similarity
        from portrait_fk.rewards.identity import IdentityReward
        from portrait_fk.rewards.lighting import LightMeter
        from portrait_fk.rewards.vibe import ClipEncoder

        self.clip = ClipEncoder("openai/clip-vit-base-patch16")
        self.lighting = LightMeter(light)
        # an image without a detectable face counts as no likeness at all, instead of being dropped
        self.identity = IdentityReward(reference_face, model_name="facenet", no_face_score=0.0)
        self.quality = registry.get(quality) if quality else None
        self._similarity = pairwise_mean_similarity

    def __call__(self, images, prompt: str) -> Dict[str, List[float]]:
        marks = {"identity": self.identity(images), "lighting": self.lighting(images)}
        marks["face_found"] = [float(f) for f in self.identity.last_face_found]
        if self.quality is not None:
            marks["quality"] = self.quality(images, [prompt] * len(images))
        # mean CLIP similarity to the other images of the run: high = near-duplicates
        marks["similarity"] = self._similarity(self.clip.images(images)).tolist()
        return marks


def total_score(components: Dict[str, List[float]], weights: Dict[str, float]) -> np.ndarray:
    """
    Per-image steering score. Population terms such as diversity are left out: their value
    depends on which method made the other images, and a user only sees one image.
    """
    return sum(weights[k] * np.asarray(v) for k, v in components.items() if k in weights and k not in POPULATION_TERMS)


def best_of_k(select, value, k: float) -> float:
    """
    Expected `value` of the picked image when k of these images are drawn at random and the one
    with the highest `select` is kept. Exact, so one pool gives the best-of-N baseline for every
    N up to its size. A fractional k is interpolated.
    """
    value = np.asarray(value, dtype=float)[np.argsort(select)]
    n = len(value)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} needs 1 <= k <= {n}")
    lo = int(k)
    if k != lo:
        return (1 - (k - lo)) * best_of_k(range(n), value, lo) + (k - lo) * best_of_k(range(n), value, lo + 1)
    # the image with r images ranked below it wins if the other lo-1 draws all come from those r
    return float(sum(comb(r, lo - 1) * v for r, v in enumerate(value)) / comb(n, lo))
