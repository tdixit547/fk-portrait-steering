"""High-level entry point: one steered (or unsteered) generation with a traced particle tree."""

from __future__ import annotations

import contextlib
import io
import time
from dataclasses import asdict, dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch

from portrait_fk import rewards as reward_registry
from portrait_fk.parts import SWAP_FROM, PartTable, Unfinished, coarse
from portrait_fk.tracing import RunTracer
from portrait_fk.trust import TrustTable


@dataclass
class SteerConfig:
    num_particles: int = 4
    time_steps: int = 50
    lmbda: float = 10.0
    potential_type: str = "max"  # max | add | diff | rt
    adaptive_resampling: bool = True
    resample_frequency: int = 5
    # Start late enough that x0 predictions contain a detectable face (see IdentityReward).
    resampling_t_start: int = 15
    resampling_t_end: int = 40
    guidance_scale: float = 7.5
    # eta > 0 is required: with deterministic DDIM, resampled copies never diverge.
    eta: float = 1.0
    use_smc: bool = True
    # Beyond the official recipe (see portrait_fk/tracing.py):
    watch: bool = False  # score previews, never resample
    swap_tests: Tuple[int, ...] = ()  # with watch: cut-offs between light and rest to try on the finished images
    ess_target: Optional[float] = None  # steady selection pressure; needs potential_type="diff"
    height: Optional[int] = None  # None = model default (512 for SD1.5)
    width: Optional[int] = None

    @classmethod
    def for_steps(cls, time_steps: int, **kw) -> "SteerConfig":
        """Default schedule rescaled to `time_steps`: resample from 30% to 80% of the way, every 10%."""
        schedule = dict(
            resampling_t_start=round(0.3 * time_steps),
            resampling_t_end=round(0.8 * time_steps),
            resample_frequency=max(1, round(0.1 * time_steps)),
        )
        return cls(time_steps=time_steps, **{**schedule, **kw})

    def keep_faces(self) -> "SteerConfig":
        """
        Nobody is dropped: all count the same, so nobody is copied. With `parts`, everyone gets the best light at the moment
        when light may change hands. The best picture is chosen at the end. See scripts/four_faces.py.
        """
        once = round(SWAP_FROM * self.time_steps)
        return replace(self, potential_type="diff", ess_target=float(self.num_particles), resampling_t_start=once, resampling_t_end=once)

    def fkd_args(self, reward_name: str, tracer: Optional[RunTracer], **extra) -> dict:
        return dict(
            use_smc=self.use_smc,
            potential_type=self.potential_type,
            lmbda=self.lmbda,
            num_particles=self.num_particles,
            adaptive_resampling=self.adaptive_resampling,
            resample_frequency=self.resample_frequency,
            resampling_t_start=self.resampling_t_start,
            resampling_t_end=self.resampling_t_end,
            time_steps=self.time_steps,
            guidance_reward_fn=reward_name,
            # Start of the running max. The official default of 0 clamps every negative reward to 0,
            # which silently switches steering off for composite rewards that go negative.
            reward_min_value=-1e6 if self.potential_type == "max" else 0.0,
            tracer=tracer,
            watch=self.watch,
            swap_tests=self.swap_tests,
            ess_target=self.ess_target,
            **extra,
        )


def signal_after(scheduler, step: int) -> float:
    """How much of the clean picture is in the latents after this many steps, from 0 (only noise) to 1."""
    later = scheduler.timesteps[step + 1:step + 2]
    return float(scheduler.alphas_cumprod[int(later[0])] if len(later) else scheduler.final_alpha_cumprod) ** 0.5


def steer(
    pipe,
    prompt: str,
    reward: Union[str, Callable],
    cfg: SteerConfig = SteerConfig(),
    *,
    seed: int = 0,
    negative_prompt: Optional[str] = "blurry, deformed, low quality, extra fingers, nude",
    ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
    out_dir: Optional[str] = None,
    final_scorers: Optional[Dict[str, Callable]] = None,
    trust: Optional[TrustTable] = None,
    parts: Optional[PartTable] = None,
    given_light: Optional[torch.Tensor] = None,
    save_images: bool = True,
):
    """
    Run one FK-steered generation (or a plain N-sample baseline if cfg.use_smc is False).

    Returns (pil_images, tracer). With out_dir set, writes trace.json, per-step
    thumbnails and final images for the viewer. With `trust`, early scores are
    translated into predicted final scores before particles are compared (needs a
    CompositeReward, so that each judge can be translated separately). With `parts` as
    well, every image is judged in the best light that any of them has, and its child can
    take that light over. `given_light`, the latents of any picture, replaces that light.
    """
    if callable(reward):
        reward_registry.register("__run__", reward)
        reward_name, reward_fn = "__run__", reward
    else:
        reward_name, reward_fn = reward, reward_registry.get(reward)

    tracer = RunTracer(out_dir=out_dir, save_images=save_images)
    if hasattr(reward_fn, "last_components"):
        tracer.component_source = lambda: reward_fn.last_components
    tracer.meta.update(prompt=prompt, seed=seed, config=asdict(cfg), reward=reward_name)

    n = cfg.num_particles
    torch.manual_seed(seed)  # also seeds torch.multinomial inside resampling
    generator = torch.Generator(pipe.device).manual_seed(seed)

    # the toy world's latents aren't images, so it brings its own idea of coarse; a slow machine can bring a quicker decoder
    beyond = {"device": pipe.device, "coarse": getattr(pipe, "coarse", coarse), "preview": getattr(pipe, "preview", None)}
    if parts is not None and trust is None:
        raise ValueError("parts needs trust: the two parts are compared on predicted final scores")
    if given_light is not None and parts is None:
        raise ValueError("given_light needs parts: they say how much of a picture is its light")
    if trust is not None:
        def predict_final(step, components):
            predicted = trust.predict(step, components)
            return {"all": reward_fn.combine(predicted)} if parts is None else parts.split(predicted, reward_fn.weights)

        beyond.update(predict_final=predict_final, trust_corr=trust.corr)
    if parts is not None:
        beyond.update(cut=parts.cut, mixing_cost=parts.total_cost(reward_fn.weights), swap_from=round(SWAP_FROM * cfg.time_steps),
                      signal=lambda step: signal_after(pipe.scheduler, step))
        tracer.meta["parts"] = asdict(parts)
        if given_light is not None:
            beyond["given_light"] = Unfinished(given_light, torch.randn(given_light.shape, generator=torch.Generator().manual_seed(seed)).to(given_light))

    kwargs = {}
    if ip_adapter_image_embeds is not None:
        kwargs["ip_adapter_image_embeds"] = ip_adapter_image_embeds

    memo = getattr(pipe, "memo", None)  # see portrait_fk/memo.py
    saved_before = memo.saved_seconds if memo else 0.0
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # the official pipeline prints all its settings, every time
        out = pipe(
            prompt=[prompt] * n,
            negative_prompt=[negative_prompt] * n if negative_prompt else None,
            num_inference_steps=cfg.time_steps,
            guidance_scale=cfg.guidance_scale,
            eta=cfg.eta,
            height=cfg.height,
            width=cfg.width,
            generator=generator,
            fkd_args=cfg.fkd_args(reward_name, tracer, **beyond),
            **kwargs,
        )
    images = out.images if hasattr(out, "images") else out[0]
    tracer.meta["wall_seconds"] = time.time() - t0 - tracer.own_seconds + (memo.saved_seconds - saved_before if memo else 0.0)

    scores = {"reward": list(reward_fn(images, [prompt] * n))}
    if hasattr(reward_fn, "last_components"):
        scores.update({f"reward/{k}": v for k, v in reward_fn.last_components.items()})
    for name, fn in (final_scorers or {}).items():
        scores[name] = list(fn(images, [prompt] * n))

    tracer.record_final(images, scores)
    tracer.save()
    return images, tracer
