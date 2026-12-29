"""
A toy portrait world, for rehearsing the whole experiment on a laptop.

A "portrait" is a vector with three parts, drawn as a cartoon: lighting (4 numbers), quality (16)
and identity (32). The more a part varies between portraits, the earlier in denoising it settles.
How much each varies is set so that the toy judges can see as early as the real ones did on the
plain runs of scripts/two_parent_test.py: lighting almost from the start, likeness halfway,
quality near the end.

The denoiser is exact (Gaussian prior) and the noise schedule and sampler are SD1.5's (DDIM,
eta=1), so the steering code is the same code that runs on the GPU. Numbers from this world
test the method and the report. They say nothing about real portraits.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw

from portrait_fk.rewards.composite import CompositeReward
from portrait_fk.rewards.diversity import pairwise_mean_similarity

PARTS = {"lighting": (4, 12.0), "quality": (16, 0.45), "identity": (32, 0.9)}  # name: (size, spread)
DIM = sum(n for n, _ in PARTS.values())
SPREAD = torch.cat([torch.full((n,), s) for n, s in PARTS.values()])
SLICE, _at = {}, 0
for _name, (_n, _) in PARTS.items():
    SLICE[_name] = slice(_at, _at + _n)
    _at += _n


def _direction(size: int, seed: int) -> torch.Tensor:
    v = torch.randn(size, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


class Judge:
    """
    Cosine similarity of one part of the portrait to a target, like ArcFace or CLIP scores.
    With caution=0 the judge gives full-size scores even to blurry previews it can't really read;
    with caution=1 its scores shrink when little detail is visible, so there is little to correct.
    """

    def __init__(self, part: str, target: torch.Tensor, caution: float = 0.0):
        size, spread = PARTS[part]
        self.part, self.target, self.floor = part, target, caution * size * spread ** 2

    def __call__(self, images, prompts=None) -> List[float]:
        v = torch.stack([im.vec for im in images])[:, SLICE[self.part]]
        return ((v @ self.target) / (v.pow(2).sum(1) + self.floor + 1e-9).sqrt()).tolist()


def _sameness(images, prompts=None) -> torch.Tensor:
    v = torch.stack([im.vec for im in images]) / SPREAD
    return pairwise_mean_similarity(v / v.norm(dim=1, keepdim=True))


def _blur_matrix(leak: float) -> torch.Tensor:
    """A rotation that tilts every number's axis a little, so that no cut separates the parts perfectly."""
    noise = torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(7))
    return torch.matrix_exp(leak * (noise - noise.T) / DIM ** 0.5)


class ToyPipe:
    """Stands in for the Stable Diffusion pipeline: same call signature, exact denoiser."""

    device = torch.device("cpu")

    def __init__(self, leak: float = 0.0):
        self.axes = _blur_matrix(leak)

    def coarse(self, x: torch.Tensor, cut: int) -> torch.Tensor:
        """Like parts.coarse: the part of x made of its cut x cut coarsest numbers."""
        kept = self.axes[: cut ** 2]
        return x @ kept.T @ kept

    def __call__(self, prompt, num_inference_steps, eta, generator, fkd_args, **_):
        from diffusers import DDIMScheduler

        from portrait_fk.rewards import get_reward_function
        from portrait_fk.tracing import TracedFKD

        self.scheduler = sched = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                               clip_sample=False, set_alpha_to_one=False, steps_offset=1)
        sched.set_timesteps(num_inference_steps)
        seen: List[Image.Image] = []

        def decode(x0):
            seen[:] = [draw(v) for v in x0]
            return torch.stack([torch.from_numpy(np.array(im)).permute(2, 0, 1) for im in seen]).float() / 127.5 - 1

        fkd = None
        if fkd_args and fkd_args["use_smc"]:
            fkd = TracedFKD(
                latent_to_decode_fn=decode,
                reward_fn=lambda _: torch.tensor(get_reward_function(fkd_args["guidance_reward_fn"], seen, prompt)),
                **fkd_args,
            )
        x = torch.randn(len(prompt), DIM, generator=generator)
        for i, t in enumerate(sched.timesteps):
            a = sched.alphas_cumprod[t]
            x0 = a.sqrt() * SPREAD ** 2 * x / (a * SPREAD ** 2 + 1 - a)  # exact E[x0 | x_t]
            step = sched.step((x - a.sqrt() * x0) / (1 - a).sqrt(), t, x, eta=eta, generator=generator)
            x = step.prev_sample
            if fkd is not None:
                x, _ = fkd.resample(sampling_idx=i, latents=x, x0_preds=step.pred_original_sample)
        return ([draw(v) for v in x],)


class ToyWorld:
    """Same interface as experiment.RealWorld."""

    toy = True

    def __init__(self, n_faces: int = 6, n_prompts: int = 4, caution: float = 0.0, leak: float = 0.0):
        self.faces = [f"person{i}" for i in range(n_faces)]
        self.prompts = [{"name": f"light {j}", "prompt": f"toy portrait, lighting {j}"} for j in range(n_prompts)]
        self.people: Dict[str, str] = {}  # no words needed
        self.pipe, self.caution = ToyPipe(leak), caution

    def embeds(self, face):
        return None

    def _targets(self, face: str, p_idx: int) -> Dict[str, torch.Tensor]:
        seeds = {"identity": 100 + self.faces.index(face), "lighting": 200 + p_idx, "quality": 300}
        return {k: _direction(PARTS[k][0], s) for k, s in seeds.items()}

    def target_picture(self, face: str, p_idx: int) -> Image.Image:
        """A portrait that every steering judge gives full marks."""
        targets = self._targets(face, p_idx)
        return draw(torch.cat([targets[k] * spread * size ** 0.5 for k, (size, spread) in PARTS.items()]))

    def reward(self, face: str, p_idx: int, weights: Dict[str, float]) -> CompositeReward:
        terms = {k: Judge(k, t, self.caution) for k, t in self._targets(face, p_idx).items()}
        terms["diversity"] = lambda images, prompts=None: (-_sameness(images)).tolist()
        return CompositeReward(terms, {k: weights.get(k, 0.0) for k in terms})

    def judges(self, face: str, p_idx: int):
        """Independent judges: related to the steering judges, but looking for something slightly different."""
        panel = {}
        for n, (k, t) in enumerate(self._targets(face, p_idx).items()):
            tilted = t + 0.35 * _direction(len(t), 400 + n)
            panel[k] = Judge(k, tilted / tilted.norm())
        return lambda images, prompt: {
            **{k: j(images) for k, j in panel.items()}, "face_found": [1.0] * len(images), "similarity": _sameness(images).tolist(),
        }


def draw(vec: torch.Tensor, size: int = 128) -> Image.Image:
    """Cartoon of a portrait vector. A preview with little identity detail looks like an average face."""
    light, comp, face = (np.clip((vec[SLICE[k]] / PARTS[k][1]).numpy(), -2, 2) for k in PARTS)
    s = size / 64
    warm, bright, side = light[0] / 2, 0.62 + 0.13 * light[1], light[2] / 2

    ramp = np.linspace(-1, 1, size)[None, :, None] * side  # light comes from one side
    tint = np.array([1 + 0.35 * warm, 1.0, 1 - 0.35 * warm])
    base = np.array([150 + 20 * light[3], 160, 175])
    im = Image.fromarray(np.clip(np.broadcast_to(base * bright * tint * (1 + 0.45 * ramp), (size, size, 3)), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    cx, cy = 32 + 2.5 * comp[0], 34 + 1.5 * comp[1]
    w, h = 13 + 1.6 * face[0], 17 + 1.6 * face[1]
    skin = np.array([205, 165, 135]) + 22 * face[2]
    hair = np.array([80, 60, 50]) + np.array([38, 22, 10]) * face[3]
    shade = lambda c: tuple(int(v) for v in np.clip(np.asarray(c) * (0.45 + bright) * tint * 0.95, 0, 255))
    box = lambda x, y, rx, ry: [(x - rx) * s, (y - ry) * s, (x + rx) * s, (y + ry) * s]

    d.ellipse(box(cx, cy - 4 - face[4], w + 2.5, h + 2 + face[4]), fill=shade(hair))
    d.rectangle(box(cx, cy + h, 5, 8), fill=shade(skin * 0.85))
    d.ellipse(box(cx, cy + 1, w, h), fill=shade(skin))
    gap, eye, brow = 5.5 + face[5], 1.5 + 0.35 * face[6], 5 + 0.7 * face[7]
    for sign in (-1, 1):
        x, y = cx + sign * gap, cy - 1
        d.ellipse(box(x, y, eye + 0.8, eye), fill=(245, 245, 240))
        d.ellipse(box(x, y, eye * 0.6, eye * 0.8), fill=(35, 30, 30))
        d.line([(x - 2.6) * s, (y - brow + sign * face[8] * 0.7) * s, (x + 2.6) * s, (y - brow - sign * face[8] * 0.7) * s],
               fill=shade(hair * 0.8), width=max(1, int(1.1 * s)))
    d.line([cx * s, cy * s, (cx + 0.8 * face[9]) * s, (cy + 4.5 + face[10]) * s], fill=shade(skin * 0.7), width=max(1, int(0.8 * s)))
    mouth, curve = 4.5 + face[11], 1.6 * face[12]
    pts = [((cx + mouth * u) * s, (cy + 9 + curve * (1 - u * u)) * s) for u in np.linspace(-1, 1, 9)]
    d.line(pts, fill=shade([150, 60, 60]), width=max(1, int(1.2 * s)))
    if face[13] > 0.6:  # glasses
        for sign in (-1, 1):
            d.ellipse(box(cx + sign * gap, cy - 1, 4, 3.4), outline=(30, 30, 40), width=max(1, int(0.8 * s)))
    im.vec = vec.detach().clone()
    return im
