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
  light_from[s][i] = the second parent, if that child gets its light from someone else:
                     [step, slot] of the candidate, which may be from an earlier step,
                     or "given" for a picture from outside

Options that go beyond the official recipe (all off by default):
  watch          score every preview but never resample (baseline + calibration data)
  swap_tests     at the end of a watched run, swap the light between finished images and score them
  predict_final  turn early scores into predicted final scores, for the whole image or for its
                 light and the rest of it separately (see portrait_fk/trust.py and parts.py)
  ess_target     choose the selection strength at each check, instead of a fixed lambda
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from portrait_fk.parts import Unfinished, coarse, mix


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
        preview: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,  # a quicker decoder for the checks
        device: Optional[torch.device] = None,  # where the latents are; the vendored pipelines don't say
        tracer: Optional[RunTracer] = None,
        ess_threshold: float = 0.5,
        watch: bool = False,
        swap_tests: Sequence[int] = (),  # cut-offs between light and rest to try, see parts.py
        predict_final: Optional[Callable[[int, Dict[str, List[float]]], Dict[str, List[float]]]] = None,
        trust_corr: Optional[Callable[[int], Dict[str, float]]] = None,  # recorded for the viewer
        coarse: Callable[[torch.Tensor, int], torch.Tensor] = coarse,  # which part of a picture is its light, see parts.py
        cut: Optional[int] = None,
        signal: Callable[[int], float] = lambda step: 0.0,  # how much of the clean picture is in the latents after a step
        mixing_cost: float = 0.0,  # expected change in score from mixing itself, 0 or less
        swap_from: int = 0,  # the light changes hands from this step on
        given_light: Optional[Unfinished] = None,  # any picture: everyone gets its light, instead of the best one among them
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
        self.decode = preview or latent_to_decode_fn
        self.device = device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tracer = tracer
        self.ess_threshold = ess_threshold
        self.watch = watch
        self.swap_tests = swap_tests
        self.predict_final = predict_final
        self.trust_corr = trust_corr
        self.coarse = coarse
        self.cut = cut
        self.signal = signal
        self.mixing_cost = mixing_cost
        self.swap_from = swap_from
        self.ess_target = ess_target
        self.max_strength = max_strength
        self.base = torch.zeros(num_particles, device=device)  # steady selection: each particle's score when it was last selected
        self.best_light: Optional[dict] = None  # the best light on offer: its predicted score, its owner's picture and where it was seen
        if given_light is not None:
            self.best_light = {"score": torch.tensor(1e3, device=device), "picture": given_light, "from": "given"}  # beats every other
        self.has_best = torch.zeros(num_particles, dtype=torch.bool, device=device)  # who has it already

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
        population_images = self.decode(x0_preds)
        rs_candidates = self.reward_fn(population_images).to(self.device).float()
        raw_rewards = rs_candidates.tolist()
        is_last = sampling_idx == self.time_steps - 1

        extra = {}
        scores = {"all": rs_candidates}
        if self.predict_final is not None and not is_last:  # at the last step the preview is the final image
            predicted = self.predict_final(sampling_idx, self.tracer.component_source())
            scores = {part: torch.tensor(v, dtype=torch.float32, device=self.device) for part, v in predicted.items()}
            rs_candidates = sum(scores.values())
            if self.trust_corr is not None:
                extra["trust"] = self.trust_corr(sampling_idx)

        indices = torch.arange(self.num_particles, device=self.device)
        relit = torch.zeros(self.num_particles, dtype=torch.bool, device=self.device)
        do_resample = False
        if self.ess_target is not None and not is_last:
            own = indices
            rs_candidates, normalized_w, indices, relit = self._steady_selection(sampling_idx, scores, latents, x0_preds, extra)
            do_resample = bool(relit.any()) or not torch.equal(indices, own)
        elif self.watch or self.ess_target is not None:
            # watching, or the end of steady steering, where the best finished image is simply picked afterwards
            normalized_w = torch.full((self.num_particles,), 1.0 / self.num_particles, device=self.device)
        else:
            rs_candidates, log_w, normalized_w, do_resample = self._official_weights(rs_candidates, is_last)
            if do_resample:
                indices = torch.multinomial(normalized_w, num_samples=self.num_particles, replacement=True)

        if self.tracer is not None:
            self.tracer.meta["check_seconds"] = self.tracer.meta.get("check_seconds", 0.0) + time.time() - t0
            self.tracer.record(
                sampling_idx=sampling_idx,
                images=population_images,
                rewards=rs_candidates.tolist(),
                raw_rewards=raw_rewards,
                weights=normalized_w.tolist(),
                ess=(1.0 / normalized_w.pow(2).sum()).item(),
                resampled=do_resample,
                parents=indices.tolist(),
                **extra,
            )
            if self.watch and is_last and self.swap_tests:
                self._swap_test(x0_preds)

        if self.ess_target is None:
            self.population_rs = rs_candidates[indices]
            if do_resample:
                self.log_product_of_potentials = (self.log_product_of_potentials + log_w)[indices]
        if not do_resample:
            return latents, population_images
        children = latents[indices]
        if relit.any():
            children[relit] = mix(self.best_light["picture"].at(self.signal(sampling_idx))[None], children[relit], self.cut, self.coarse)
        return children, population_images[indices]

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

    def _steady_selection(self, sampling_idx: int, scores: Dict[str, torch.Tensor], latents: torch.Tensor, x0_preds: torch.Tensor, extra: dict):
        """
        Same selection pressure at every check: weigh each particle by its improvement since the
        last selection, at the strength that leaves `ess_target` effective particles.

        With scores for {"light", "rest"}, a particle is judged by the best child it could have: its
        rest in its own light, or in the best light on offer minus what mixing costs. So a good face
        in bad light is no longer thrown away. Where mixing costs more than it brings, particles are
        simply judged as they are.

        Children get the light once this no longer changes their face, from step `swap_from` on.
        Until then the best light is remembered, even if its owner is dropped.
        """
        n = self.num_particles
        parents = torch.arange(n, device=self.device)
        relit = torch.zeros(n, dtype=torch.bool, device=self.device)
        if "light" in scores:
            light = torch.nan_to_num(scores["light"], nan=-1e30)
            i = int(light.argmax())
            if self.best_light is None or self.has_best.any() or light[i] > self.best_light["score"]:  # a living owner has the newer score
                picture = Unfinished.of(latents[i], x0_preds[i], self.signal(sampling_idx))
                self.best_light = {"score": light[i], "picture": picture, "from": [len(self.tracer.steps), i]}
                self.has_best = parents == i
            offer = torch.where(self.has_best, -1e30, self.best_light["score"] + self.mixing_cost)
            score, wants = scores["rest"] + torch.maximum(light, offer), offer > light
        else:
            score = scores["all"]
        weights, extra["strength"] = weights_for_ess(torch.nan_to_num(score - self.base, nan=-1e30), self.ess_target, self.max_strength)
        if (1.0 / weights.pow(2).sum()).item() < self.ess_threshold * n:
            parents = torch.multinomial(weights, n, replacement=True)
            self.base = score[parents]
        if "light" in scores:
            if sampling_idx >= self.swap_from:
                relit = wants[parents]
            self.has_best = self.has_best[parents] | relit
            extra["light_from"] = [self.best_light["from"] if r else None for r in relit.tolist()]
        return score, weights, parents, relit

    def _swap_test(self, finished: torch.Tensor) -> None:
        """Swap the light between finished images and let the judges score the results: whose score does the child get?"""
        n = self.num_particles
        rest = torch.arange(n, device=self.device)
        tests = []
        for k, cut in enumerate(self.swap_tests):
            light = (rest + 1 + k % (n - 1)) % n
            self.reward_fn(self.decode(mix(finished[light], finished, cut, self.coarse)))
            tests.append({"cut": cut, "light": light.tolist(), "rest": rest.tolist(), "components": dict(self.tracer.component_source())})
        self.tracer.meta["swap_tests"] = tests
