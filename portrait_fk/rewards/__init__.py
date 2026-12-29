"""
Reward registry. This module is installed as `rewards` inside the vendored
pipeline (see portrait_fk.vendor.patch), so its `get_reward_function` signature
must match the original: (reward_name, images, prompts, metric_to_chase).

A reward is any callable `fn(images: List[PIL.Image], prompts: List[str]) -> List[float]`.
Register one with `register("name", fn)` and pass `guidance_reward_fn="name"` in fkd_args.
"""

from __future__ import annotations

from typing import Callable, Dict, List

RewardFn = Callable[[list, List[str]], List[float]]

_REGISTRY: Dict[str, RewardFn] = {}


def register(name: str, fn: RewardFn) -> RewardFn:
    _REGISTRY[name] = fn
    return fn


def get(name: str) -> RewardFn:
    if name not in _REGISTRY:
        _register_builtin(name)
    if name not in _REGISTRY:
        raise ValueError(f"Unknown reward '{name}'. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def get_reward_function(reward_name, images, prompts, metric_to_chase=None):
    return get(reward_name)(images, list(prompts))


def _register_builtin(name: str) -> None:
    """Lazily construct built-in single-model rewards so unused models never load."""
    if name == "PickScore":
        from .quality import PickScore

        register(name, PickScore())
    elif name == "ImageReward":
        from .quality import ImageRewardScorer

        register(name, ImageRewardScorer())
    elif name == "Aesthetic":
        from .quality import AestheticScore

        register(name, AestheticScore())
