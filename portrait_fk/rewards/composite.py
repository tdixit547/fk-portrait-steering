"""Weighted sum of reward terms, with per-term values exposed for tracing."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional


class CompositeReward:
    """
    total = sum_k weight_k * term_k(images, prompts)

    Terms should already be on roughly comparable scales (each module documents
    its range). `last_components` holds the unweighted per-term values from the
    most recent call; RunTracer reads it via `component_source`.
    """

    def __init__(self, terms: Dict[str, Callable], weights: Optional[Dict[str, float]] = None):
        self.terms = terms
        self.weights = {k: 1.0 for k in terms} | (weights or {})
        self.last_components: Dict[str, List[float]] = {}

    def __call__(self, images, prompts: List[str]) -> List[float]:
        comps = {k: list(fn(images, prompts)) for k, fn in self.terms.items() if self.weights.get(k, 0) != 0}
        self.last_components = comps
        return self.combine(comps)

    def combine(self, components: Dict[str, List[float]]) -> List[float]:
        """Weighted total per image from per-term values."""
        n = len(next(iter(components.values())))
        return [sum(self.weights[k] * v[i] for k, v in components.items()) for i in range(n)]


def build_portrait_reward(
    *,
    reference_face=None,
    light=None,
    vibe_text: Optional[str] = None,
    weights: Optional[Dict[str, float]] = None,
    quality: Optional[str] = "PickScore",
    include_personal=None,
    no_face_score: float = 0.0,
    clip_model: str = "openai/clip-vit-base-patch16",
) -> CompositeReward:
    """
    Assemble the portrait reward from whichever inputs are given. `light` is a dict of light
    readings to aim for, or a photo whose light should be matched (see lighting.py).
    `include_personal` is a judge of one person's taste, or several under their names (see personal.py).

    The terms are on very different scales. The default weights are guesses that put each term's
    typical spread between about 0.25 and 0.6, good enough for a demo (use lambda around 5).
    The experiment uses trust.balanced_weights, which measures the spreads instead.
    """
    terms = {}
    if reference_face is not None:
        from .identity import IdentityReward

        terms["identity"] = IdentityReward(reference_face, no_face_score=no_face_score)
    if light is not None:
        from .lighting import LightMeter

        terms["lighting"] = LightMeter(light)
    if vibe_text:
        from .vibe import ClipEncoder, VibeTextReward

        terms["vibe"] = VibeTextReward(vibe_text, encoder=ClipEncoder(clip_model))
    if quality:
        from . import get

        terms["quality"] = get(quality)
    if include_personal is not None:
        terms.update(include_personal if isinstance(include_personal, dict) else {"personal": include_personal})

    default = {"identity": 10.0, "lighting": 1.0, "vibe": 5.0, "quality": 50.0, "personal": 1.0, "diversity": 10.0}
    weights = {**default, **(weights or {})}
    if weights["diversity"] != 0:
        from .diversity import DiversityPenalty
        from .vibe import ClipEncoder

        terms["diversity"] = DiversityPenalty(encoder=ClipEncoder(clip_model))
    return CompositeReward(terms, {k: weights[k] for k in terms})
