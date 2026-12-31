"""
The two parts of a portrait: its light, and everything else.

Broad light and colour live in the coarsest spatial frequencies of a picture, a face in the finer
ones. `mix(light, rest)` builds a child with two parents: the light of one and the rest of the other.

Why this may be done halfway through denoising: `coarse` is an orthogonal projection. If both
parents are "clean picture + Gaussian noise" at the same noise level, the child is exactly
"mixed clean picture + Gaussian noise" at that level. The denoiser can't tell it from an ordinary
unfinished image, and finishes both halves as one picture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

CUTS = (1, 2, 4, 8, 16)  # cut-offs tried by the swap tests; SD1.5 latents are 64 x 64
SWAP_FROM = 0.6  # of the way: a light that arrives earlier also changes the face, see scripts/two_parent_test.py


def _cosines(cut: int, size: int, like: torch.Tensor) -> torch.Tensor:
    """The first `cut` rows of the orthonormal DCT-II matrix for signals of length `size`."""
    k = torch.arange(cut, dtype=torch.float64)[:, None]
    i = torch.arange(size, dtype=torch.float64)[None]
    rows = torch.cos(math.pi * (i + 0.5) * k / size) * math.sqrt(2 / size)
    rows[0] /= math.sqrt(2)
    return rows.to(like)


def coarse(x: torch.Tensor, cut: int) -> torch.Tensor:
    """The part of x (..., H, W) made of its `cut` x `cut` lowest spatial frequencies."""
    rows, cols = _cosines(cut, x.shape[-2], x), _cosines(cut, x.shape[-1], x)
    return rows.T @ (rows @ x @ cols.T) @ cols


def mix(light: torch.Tensor, rest: torch.Tensor, cut: int, coarse=coarse) -> torch.Tensor:
    """A child: the coarse part of `light`, everything finer from `rest`."""
    return rest + coarse(light - rest, cut)


@dataclass
class Unfinished:
    """
    An unfinished picture, taken apart into the model's estimate of the finished one and the noise.
    `at(signal)` puts it together again for any later moment, so that its light can be used then.
    """

    clean: torch.Tensor
    noise: torch.Tensor

    @classmethod
    def of(cls, latents: torch.Tensor, clean: torch.Tensor, signal: float) -> "Unfinished":
        """`signal` is how much of the clean picture the latents contain, between 0 and 1."""
        return cls(clean, (latents - signal * clean) / (1 - signal ** 2) ** 0.5)

    def at(self, signal: float) -> torch.Tensor:
        return signal * self.clean + (1 - signal ** 2) ** 0.5 * self.noise


@dataclass
class PartTable:
    """
    Where each judge looks, measured by swapping the light between finished images.

    share[judge]  how much of its score travels with the light: 1 = it only looks at the light,
                  0 = it only looks at the rest
    cost[judge]   what mixing itself does to its score, whoever the parents are (usually negative)
    """

    cut: int
    share: Dict[str, float]
    cost: Dict[str, float]

    def split(self, components: Dict[str, List[float]], weights: Dict[str, float]) -> Dict[str, List[float]]:
        """Divide each image's weighted score into what its light brings and what the rest brings."""
        light = _weighted(components, {k: weights[k] * self.share.get(k, 0.0) for k in components})
        rest = _weighted(components, {k: weights[k] * (1 - self.share.get(k, 0.0)) for k in components})
        return {"light": light.tolist(), "rest": rest.tolist()}

    def also_for(self, same_eyes: Dict[str, str]) -> "PartTable":
        """With more judges, {new: measured one}, that look at the same part of a picture. See TrustTable.also_for."""
        return PartTable(self.cut, {**self.share, **{new: self.share[old] for new, old in same_eyes.items()}}, self.cost)

    def total_cost(self, weights: Dict[str, float]) -> float:
        """What mixing does to the weighted score: 0 or less, because an apparent gain from mixing as such is luck."""
        return min(0.0, sum(weights.get(k, 0.0) * c for k, c in self.cost.items()))

    def advantage(self, runs: List[Dict[str, List[float]]], weights: Dict[str, float]) -> float:
        """Average over runs: best expected child of any two parents, minus the best single image."""
        gains = []
        for components in runs:
            part = {k: np.array(v) for k, v in self.split(components, weights).items()}
            pairs = part["light"][:, None] + part["rest"][None] + self.total_cost(weights)
            alone = part["light"] + part["rest"]
            np.fill_diagonal(pairs, alone)
            gains.append(pairs.max() - alone.max())
        return float(np.mean(gains))


def _last_check(trace: dict) -> Dict[str, List[float]]:
    """Scores of the finished images, seen through the same decoder as the swapped ones."""
    candidates = trace["steps"][-1]["candidates"]
    return {judge: [c["components"][judge] for c in candidates] for judge in candidates[0]["components"]}


def _weighted(components: Dict[str, List[float]], weights: Dict[str, float]) -> np.ndarray:
    return sum(weights[k] * np.asarray(v, dtype=float) for k, v in components.items())


def fit_parts(traces: List[dict], skip=("diversity",)) -> Dict[int, PartTable]:
    """
    One PartTable per tested cut-off, from watched runs with swap tests. For a child with the light
    of image A and the rest of image B, fit:   score(child) - score(B)  ~  cost + share * (score(A) - score(B))
    """
    points: Dict[int, Dict[str, List[tuple]]] = {}
    for trace in traces:
        final = _last_check(trace)
        for test in trace["meta"].get("swap_tests", []):
            for judge, scores in test["components"].items():
                if judge in skip:
                    continue
                own = points.setdefault(test["cut"], {}).setdefault(judge, [])
                own += [(final[judge][a] - final[judge][b], s - final[judge][b]) for a, b, s in zip(test["light"], test["rest"], scores)]
    tables = {}
    for cut, judges in points.items():
        fits = {judge: share_and_cost(xy) for judge, xy in judges.items()}
        tables[cut] = PartTable(cut, {k: share for k, (share, _) in fits.items()}, {k: cost for k, (_, cost) in fits.items()})
    return tables


def share_and_cost(points: List[tuple]) -> tuple:
    """Fit y = cost + share * x, with the share kept between 0 and 1."""
    x, y = np.array(points).T
    slope = np.cov(x, y, bias=True)[0, 1] / x.var() if x.var() > 1e-12 else 0.0
    share = float(np.clip(slope, 0.0, 1.0))
    return share, float((y - share * x).mean())


def best_cut(traces: List[dict], weights: Dict[str, float]) -> PartTable:
    """The cut-off with the most to gain from two parents, judging by the plain images in `traces`."""
    from portrait_fk.tracing import final_components  # which itself needs `mix` from this file

    runs = [{k: v for k, v in final_components(t).items() if k in weights} for t in traces]
    tables = fit_parts(traces)
    if not tables:
        raise ValueError("no swap tests in these traces: watch the plain runs with swap_tests=...")
    return max(tables.values(), key=lambda table: table.advantage(runs, weights))
