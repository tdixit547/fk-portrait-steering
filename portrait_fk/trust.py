"""
Trust curves: how early can each judge's score be believed?

FK steering scores blurry previews of unfinished images. Judges differ in how early they can
see: lighting is visible in a blur, a person's likeness is not. In a "watch" run every preview
is scored but nothing is resampled, so particle i at check step t becomes final image i, and
the two scores can be compared, per judge and step:

    final score  ~  intercept + slope * early score

slope near 0: the judge can't see yet. slope near 1: take the early score at face value.
Only differences *within* a run are fitted, because resampling only ever compares particles of
the same run. No training is involved, and the watch runs double as the best-of-N baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from portrait_fk.tracing import final_components


@dataclass
class TrustTable:
    """steps[t][judge] = {slope, intercept, corr}; scale[judge] = typical spread (SD) of its final scores in one run."""

    steps: Dict[int, Dict[str, Dict[str, float]]]
    scale: Dict[str, float]

    def predict(self, step: int, components: Dict[str, List[float]]) -> Dict[str, List[float]]:
        """Translate each judge's scores on the previews at `step` into predicted scores of the finished images."""
        if step not in self.steps:
            raise KeyError(f"no trust data for step {step}; watched steps: {sorted(self.steps)}")
        out = {}
        for judge, values in components.items():
            fit = self.steps[step].get(judge)
            # population terms (diversity) describe the current set, so there is nothing to predict
            out[judge] = list(values) if fit is None else [fit["intercept"] + fit["slope"] * v for v in values]
        return out

    def corr(self, step: int) -> Dict[str, float]:
        return {judge: fit["corr"] for judge, fit in self.steps.get(step, {}).items()}

    def also_for(self, same_eyes: Dict[str, str]) -> "TrustTable":
        """
        With more judges, {new: measured one}: nobody measured the new one, but it sees with the same eyes as the other.
        Its intercept is unknown and left out, because only differences between the portraits of one run count.
        """
        steps = {step: {**fits, **{new: {**fits[old], "intercept": 0.0} for new, old in same_eyes.items()}} for step, fits in self.steps.items()}
        return TrustTable(steps, self.scale)

    @classmethod
    def from_dict(cls, d: dict) -> "TrustTable":
        """From what was once saved as JSON, which turns the step numbers into text."""
        return cls(steps={int(k): v for k, v in d["steps"].items()}, scale=d["scale"])


def centred(runs: List[np.ndarray]) -> np.ndarray:
    """Subtract each run's mean, then pool the runs."""
    return np.concatenate([r - r.mean() for r in runs])


def within_run_sd(runs: List[np.ndarray]) -> float:
    c = centred(runs)
    return float(np.sqrt((c ** 2).sum() / max(len(c) - len(runs), 1)))


def within_run_corr(x: List[np.ndarray], y: List[np.ndarray]) -> float:
    a, b = centred(x), centred(y)
    denom = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def step_components(trace: dict, step: int) -> Dict[str, np.ndarray]:
    """{judge: scores per slot} on the previews of one check step."""
    for s in trace["steps"]:
        if s["sampling_idx"] == step:
            return {k: np.array([c["components"][k] for c in s["candidates"]]) for k in s["candidates"][0]["components"]}
    raise KeyError(f"step {step} not in trace")


def fit_trust(traces: List[dict], skip=("diversity",)) -> TrustTable:
    """Fit a TrustTable from watch-run traces (runs in which nothing was resampled)."""
    if any(s["resampled"] for t in traces for s in t["steps"]):
        raise ValueError("trust must be fitted on watch runs; these traces contain resampling")
    finals = [{k: np.asarray(v) for k, v in final_components(t).items()} for t in traces]
    judges = [k for k in finals[0] if k not in skip]
    steps: Dict[int, Dict[str, Dict[str, float]]] = {}
    for step in [s["sampling_idx"] for s in traces[0]["steps"]]:
        early = [step_components(t, step) for t in traces]
        steps[step] = {}
        for k in judges:
            x, y = [e[k] for e in early], [f[k] for f in finals]
            cx, cy = centred(x), centred(y)
            sxx = float((cx ** 2).sum())
            # A judge that disagrees with its own final score gets no vote rather than a negative one.
            slope = max(float((cx * cy).sum()) / sxx, 0.0) if sxx > 1e-12 else 0.0
            steps[step][k] = {
                "slope": slope,
                "intercept": float(np.concatenate(y).mean() - slope * np.concatenate(x).mean()),
                "corr": within_run_corr(x, y),
            }
    return TrustTable(steps, {k: within_run_sd([f[k] for f in finals]) for k in finals[0]})


def balanced_weights(traces: List[dict], importance: Dict[str, float]) -> Dict[str, float]:
    """
    Reward weights under which `importance` means what it says. Judges use very different
    scales (raw PickScore/100 hardly varies between images, ArcFace varies a lot), so each is
    divided by its typical spread in plain runs. The total is scaled to spread 1, so lambda
    means "selection strength per standard deviation of the total".
    """
    finals = [final_components(t) for t in traces]
    sd = {k: within_run_sd([np.asarray(f[k]) for f in finals]) for k in importance}
    weights = {k: (importance[k] / sd[k] if sd[k] > 1e-9 else 0.0) for k in importance}
    total = within_run_sd([sum(weights[k] * np.asarray(f[k]) for k in importance) for f in finals])
    return {k: w / total for k, w in weights.items()} if total > 1e-9 else weights
