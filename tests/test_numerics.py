"""Steering must depend on reward differences only, not on the reward's offset or scale of exp()."""

import pytest
import torch

from portrait_fk.generate import SteerConfig
from portrait_fk.tracing import RunTracer, TracedFKD


def weights_with_offset(offset, potential="max", steps=8):
    """Per-step normalised weights for fixed particle rewards 0..0.3 plus a constant offset."""
    cfg = SteerConfig(num_particles=4, time_steps=steps, resampling_t_start=0, resampling_t_end=steps,
                      resample_frequency=1, adaptive_resampling=False, potential_type=potential)
    args = cfg.fkd_args("x", RunTracer())
    fkd = TracedFKD(**args, device="cpu", reward_fn=lambda x: x.mean(dim=(1, 2, 3)) + offset)
    torch.manual_seed(0)
    x = torch.arange(4.0).view(4, 1, 1, 1).expand(4, 3, 4, 4) / 10
    for i in range(steps):
        x, _ = fkd.resample(sampling_idx=i, latents=x, x0_preds=x)
    return [[c["weight"] for c in s["candidates"]] for s in args["tracer"].steps]


@pytest.mark.parametrize("offset", [-3.0, -1.0, 2.0])
def test_max_potential_ignores_constant_offset(offset):
    for a, b in zip(weights_with_offset(offset), weights_with_offset(0.0)):
        assert a == pytest.approx(b, abs=1e-3)


def test_negative_rewards_still_steer():
    first = weights_with_offset(-1.0)[0]
    assert first[3] > first[0] * 5  # exp(10 * 0.3) ~ 20x in favour of the best particle
