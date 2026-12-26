"""
Genealogy tracing for FK steering.

`TracedFKD` is a drop-in replacement for the vendored `fkd_class.FKD`. The
resampling math is identical (computed in log space); it additionally records, at every resampling
step, each candidate's reward (and reward components), the importance
weights, the ESS, and which candidate each surviving particle was copied from.

Lineage convention (used by viewer/index.html):
  step s, slot i  = the candidate evaluated in slot i at the s-th resampling step
  parents[s][i]   = index of the step-s candidate copied into slot i
  edge            = (s, parents[s][i]) -> (s+1, i)
  the final image in slot i descends from candidate parents[last][i]

Options that go beyond the official recipe (all off by default):
  watch          score every preview but never resample (baseline + trust-curve data)
  predict_final  turn early scores into predicted final scores (see portrait_fk/trust.py)
  ess_target     choose the selection strength at each check, instead of a fixed lambda
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch


class PotentialType(Enum):  # mirrors vendored fkd_class.PotentialType
    DIFF = "diff"
    MAX = "max"
    ADD = "add"
    RT = "rt"


@dataclass
class RunTracer:
    """Collects the particle tree for a single pipeline call."""

    out_dir: Optional[str] = None
    save_images: bool = True  # False: only trace.json is written
    thumb_size: int = 128
    steps: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    # set by the reward function so components can be logged next to totals
    component_source: Optional[Callable[[], Dict[str, List[float]]]] = None
    own_seconds: float = 0.0  # spent on saving thumbnails etc., so it isn't blamed on the method

    def record(self, *, sampling_idx, images, rewards, weights, ess, resampled, parents, raw_rewards=None, **extra):
        """
        `rewards` is what the weights use (e.g. the running max or a predicted final reward);
        `raw_rewards` is this step's reward_fn output. `extra` is stored on the step as is.
        """
        t0 = time.time()
        raw_rewards = rewards if raw_rewards is None else raw_rewards
        step_no = len(self.steps)
        components = self.component_source() if self.component_source else {}
        thumbs = self._save_thumbs(images, prefix=f"step{step_no:02d}") if images is not None else []
        n = len(rewards)
        self.steps.append(
            {
                "sampling_idx": int(sampling_idx),
                "ess": float(ess) if ess is not None else None,
                "resampled": bool(resampled),
                "parents": [int(p) for p in parents],
                "candidates": [
                    {
                        "slot": i,
                        "reward": float(raw_rewards[i]),
                        "effective_reward": float(rewards[i]),
                        "weight": float(weights[i]),
                        "components": {k: float(v[i]) for k, v in components.items()},
                        "thumb": thumbs[i] if thumbs else None,
                    }
                    for i in range(n)
                ],
                **extra,
            }
        )
        self.own_seconds += time.time() - t0

    def record_final(self, pil_images, final_scores: Optional[Dict[str, List[float]]] = None):
        thumbs = []
        if self.out_dir and self.save_images:
            os.makedirs(os.path.join(self.out_dir, "final"), exist_ok=True)
            for i, im in enumerate(pil_images):
                rel = f"final/{i:02d}.png"
                im.save(os.path.join(self.out_dir, rel))
                thumbs.append(rel)
        self.meta["final"] = [
            {
                "slot": i,
                "image": thumbs[i] if thumbs else None,
                "scores": {k: float(v[i]) for k, v in (final_scores or {}).items()},
            }
            for i in range(len(pil_images))
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {"meta": self.meta, "steps": self.steps}

    def save(self) -> Optional[str]:
        if not self.out_dir:
            return None
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "trace.json")
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_default)
        return path

    def _save_thumbs(self, images: torch.Tensor, prefix: str) -> List[str]:
        if not (self.out_dir and self.save_images):
            return []
        # images: decoded VAE output, (N, C, H, W) in [-1, 1]
        if images.ndim != 4 or images.shape[1] not in (1, 3):
            return []
        from PIL import Image

        os.makedirs(os.path.join(self.out_dir, "thumbs"), exist_ok=True)
        arr = ((images.detach().float().clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
        rels = []
        for i, a in enumerate(arr):
            im = Image.fromarray(a.squeeze(-1) if a.shape[-1] == 1 else a)
            im.thumbnail((self.thumb_size, self.thumb_size))
            rel = f"thumbs/{prefix}_p{i:02d}.jpg"
            im.save(os.path.join(self.out_dir, rel), quality=85)
            rels.append(rel)
        return rels


def load_trace(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def final_components(trace: Dict[str, Any]) -> Dict[str, List[float]]:
    """Unweighted reward terms on the final images, as {term: [value per slot]}."""
    final = trace["meta"]["final"]
    keys = [k for k in final[0]["scores"] if k.startswith("reward/")]
    return {k[len("reward/"):]: [f["scores"][k] for f in final] for k in keys}


def lineage_roots(trace: Dict[str, Any]) -> List[int]:
    """For each final slot, the slot it descends from at the first resampling step."""
    steps = trace["steps"]
    if not steps:
        return []
    slots = list(range(len(steps[-1]["parents"])))
    for step in reversed(steps):
        slots = [step["parents"][s] for s in slots]
    return slots


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def weights_for_ess(scores: torch.Tensor, target: float, max_strength: float):
    """
    softmax(strength * scores), with the strength chosen so that the effective sample size is
    `target`, but never above `max_strength`: if the scores barely differ, nobody is favoured much.
    Returns (weights, strength).
    """
    def ess(strength):
        return 1.0 / torch.softmax(strength * scores, dim=0).pow(2).sum().item()

    lo, hi = 0.0, max_strength
    if ess(hi) < target:
        for _ in range(40):  # ESS falls steadily as strength grows, so bisection finds it
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ess(mid) > target else (lo, mid)
    return torch.softmax(hi * scores, dim=0), hi


class TracedFKD:
    """Same constructor and `resample()` contract as vendored FKD, plus the options in the module docstring."""

    def __init__(
        self,
        *,
        potential_type,
        lmbda: float,
        num_particles: int,
        adaptive_resampling: bool,
        resample_frequency: int,
        resampling_t_start: int,
        resampling_t_end: int,
        time_steps: int,
        reward_fn: Callable[[torch.Tensor], torch.Tensor],
        reward_min_value: float = 0.0,
        latent_to_decode_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
        device: Optional[torch.device] = None,  # vendored pipelines don't pass one
        tracer: Optional[RunTracer] = None,
        ess_threshold: float = 0.5,
        watch: bool = False,
        predict_final: Optional[Callable[[int, Dict[str, List[float]]], List[float]]] = None,
        trust_corr: Optional[Callable[[int], Dict[str, float]]] = None,  # recorded for the viewer
        ess_target: Optional[float] = None,
        max_strength: float = 20.0,
        **kwargs,
    ) -> None:
        if ess_target is not None and PotentialType(potential_type) != PotentialType.DIFF:
            raise ValueError("ess_target needs potential_type='diff': it compares scores with the last selection")
        self.potential_type = PotentialType(potential_type)
        self.lmbda = lmbda
        self.num_particles = num_particles
        self.adaptive_resampling = adaptive_resampling
        self.resample_frequency = resample_frequency
        self.resampling_t_start = resampling_t_start
        self.resampling_t_end = resampling_t_end
        self.time_steps = time_steps
        self.reward_fn = reward_fn
        self.latent_to_decode_fn = latent_to_decode_fn
        self.device = device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tracer = tracer
        self.ess_threshold = ess_threshold
        self.watch = watch
        self.predict_final = predict_final
        self.trust_corr = trust_corr
        self.ess_target = ess_target
        self.max_strength = max_strength

        self.population_rs = torch.ones(num_particles, device=device) * reward_min_value
        self.log_product_of_potentials = torch.zeros(num_particles, device=device)

        interval = np.arange(resampling_t_start, resampling_t_end + 1, resample_frequency)
        self._resampling_steps = set(np.append(interval, time_steps - 1).tolist())

        if tracer is not None:
            tracer.meta.update(
                potential_type=self.potential_type.value,
                lmbda=lmbda,
                num_particles=num_particles,
                time_steps=time_steps,
                resampling_steps=sorted(int(s) for s in self._resampling_steps),
                adaptive_resampling=adaptive_resampling,
            )

    def resample(self, *, sampling_idx: int, latents: torch.Tensor, x0_preds: torch.Tensor):
        if sampling_idx not in self._resampling_steps:
            return latents, None

        if self.device.type == "cuda":
            torch.cuda.synchronize()  # so that pending denoising work isn't counted as checking time
        t0 = time.time()
        population_images = self.latent_to_decode_fn(x0_preds)
        rs_candidates = self.reward_fn(population_images).to(self.device).float()
        raw_rewards = rs_candidates.tolist()
        is_last = sampling_idx == self.time_steps - 1

        extra = {}
        if self.predict_final is not None and not is_last:  # at the last step the preview is the final image
            predicted = self.predict_final(sampling_idx, self.tracer.component_source())
            rs_candidates = torch.tensor(predicted, dtype=torch.float32, device=self.device)
            if self.trust_corr is not None:
                extra["trust"] = self.trust_corr(sampling_idx)

        if self.watch:
            normalized_w = torch.full((self.num_particles,), 1.0 / self.num_particles, device=self.device)
            log_w, do_resample = torch.zeros_like(normalized_w), False
        elif self.ess_target is not None:
            log_w, normalized_w, do_resample = self._steady_weights(rs_candidates, is_last, extra)
        else:
            rs_candidates, log_w, normalized_w, do_resample = self._official_weights(rs_candidates, is_last)
        ess = (1.0 / normalized_w.pow(2).sum()).item()

        if do_resample:
            indices = torch.multinomial(normalized_w, num_samples=self.num_particles, replacement=True)
        else:
            indices = torch.arange(self.num_particles, device=normalized_w.device)

        if self.tracer is not None:
            self.tracer.meta["check_seconds"] = self.tracer.meta.get("check_seconds", 0.0) + time.time() - t0
            self.tracer.record(
                sampling_idx=sampling_idx,
                images=population_images,
                rewards=rs_candidates.tolist(),
                raw_rewards=raw_rewards,
                weights=normalized_w.tolist(),
                ess=ess,
                resampled=do_resample,
                parents=indices.tolist(),
                **extra,
            )

        if do_resample:
            self.population_rs = rs_candidates[indices]
            self.log_product_of_potentials = (self.log_product_of_potentials + log_w)[indices]
            return latents[indices], population_images[indices]

        if self.ess_target is None:  # with ess_target, keep comparing against the last actual selection
            self.population_rs = rs_candidates
        return latents, population_images

    def _official_weights(self, rs_candidates, is_last):
        """Same weights as the official FKD, computed in log space: multiplying exp(lambda * r)
        across steps over/underflows float32, which makes all particles look equal."""
        pt = self.potential_type
        if pt == PotentialType.MAX:
            rs_candidates = torch.max(rs_candidates, self.population_rs)
            log_w = self.lmbda * rs_candidates
        elif pt == PotentialType.ADD:
            rs_candidates = rs_candidates + self.population_rs
            log_w = self.lmbda * rs_candidates
        elif pt == PotentialType.DIFF:
            log_w = self.lmbda * (rs_candidates - self.population_rs)
        elif pt == PotentialType.RT:
            log_w = self.lmbda * rs_candidates
        else:
            raise ValueError(f"potential_type {pt} not recognized")

        if is_last and pt != PotentialType.DIFF:
            log_w = log_w - self.log_product_of_potentials

        log_w = torch.nan_to_num(log_w, nan=-1e30)  # a NaN reward means "never pick this particle"
        normalized_w = torch.softmax(log_w, dim=0)
        do_resample = True
        if self.adaptive_resampling or is_last:
            ess = (1.0 / normalized_w.pow(2).sum()).item()
            do_resample = ess < self.ess_threshold * self.num_particles
        return rs_candidates, log_w, normalized_w, do_resample

    def _steady_weights(self, scores, is_last, extra):
        """
        Same selection pressure at every check: weigh each particle by its improvement since the
        last selection, at the strength that leaves `ess_target` effective particles. The last
        step never resamples, because the best finished image is simply picked afterwards.
        """
        gain = torch.nan_to_num(scores - self.population_rs, nan=-1e30)
        if is_last:
            return torch.zeros_like(gain), torch.softmax(torch.zeros_like(gain), dim=0), False
        weights, strength = weights_for_ess(gain, self.ess_target, self.max_strength)
        extra["strength"] = strength
        ess = (1.0 / weights.pow(2).sum()).item()
        return strength * gain, weights, ess < self.ess_threshold * self.num_particles
