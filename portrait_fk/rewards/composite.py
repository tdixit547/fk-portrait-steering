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
        n = len(images)
        return [sum(self.weights[k] * v[i] for k, v in comps.items()) for i in range(n)]


def build_portrait_reward(
    *,
    reference_face=None,
    vibe_text: Optional[str] = None,
    palette_image=None,
    weights: Optional[Dict[str, float]] = None,
    include_quality: bool = True,
    include_personal=None,
    no_face_score: float = 0.0,
    clip_model: str = "openai/clip-vit-large-patch14",
) -> CompositeReward:
    """
    Assemble the composite portrait reward from whichever inputs are given.
    Default weights are a starting point for a sweep, not tuned values.
    """
    from .vibe import ClipEncoder

    terms, enc = {}, None
    if reference_face is not None:
        from .identity import IdentityReward

        terms["identity"] = IdentityReward(reference_face, no_face_score=no_face_score)
    if vibe_text:
        from .vibe import VibeTextReward

        enc = enc or ClipEncoder(clip_model)
        terms["vibe"] = VibeTextReward(vibe_text, encoder=enc)
    if palette_image is not None:
        from .vibe import PaletteReward

        terms["palette"] = PaletteReward(palette_image)
    if include_quality:
        from . import get

        terms["quality"] = get("PickScore")
    if include_personal is not None:
        terms["personal"] = include_personal
    from .diversity import DiversityPenalty

    enc = enc or ClipEncoder(clip_model)
    terms["diversity"] = DiversityPenalty(encoder=enc)

    default = {"identity": 1.0, "vibe": 0.5, "palette": 0.3, "quality": 0.5, "personal": 0.5, "diversity": 0.3}
    return CompositeReward(terms, {k: default[k] for k in terms} | (weights or {}))
