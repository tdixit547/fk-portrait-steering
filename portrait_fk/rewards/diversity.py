"""
Population-level diversity penalty.

FK potentials are defined per particle, but diversity is a property of the set.
We use a per-particle surrogate: -(mean cosine similarity to the *other*
particles). After resampling, duplicated particles score ~1.0 similarity with
their copies, so this term pushes back against collapse onto one lineage.

Research note: because this depends on the rest of the population, the weights
no longer correspond to a fixed Feynman-Kac target distribution. Treat it as a
heuristic and measure its effect (see portrait_fk.eval).
"""

from __future__ import annotations

from typing import List

import torch

from .vibe import ClipEncoder


def pairwise_mean_similarity(emb: torch.Tensor) -> torch.Tensor:
    """emb: (N, D) L2-normalised. Returns (N,) mean cosine similarity to others."""
    n = emb.shape[0]
    if n < 2:
        return torch.zeros(n, device=emb.device)
    sim = emb @ emb.T
    return (sim.sum(1) - sim.diagonal()) / (n - 1)


class DiversityPenalty:
    def __init__(self, encoder: ClipEncoder = None):
        self.enc = encoder or ClipEncoder()

    def __call__(self, images, prompts=None) -> List[float]:
        return (-pairwise_mean_similarity(self.enc.images(images))).cpu().tolist()
