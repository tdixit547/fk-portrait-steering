"""Reusing UNet answers must save work without changing a single pixel."""

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")

from tests.test_integration import brightness, tiny_pipeline  # noqa: E402


class CountingNet(torch.nn.Module):
    calls = 0

    def forward(self, sample, timestep, scale=1.0, return_dict=False):
        CountingNet.calls += 1
        return (sample * scale + float(timestep),)


def test_only_identical_questions_share_an_answer():
    from portrait_fk.memo import UNetMemo

    CountingNet.calls = 0
    net = CountingNet()
    memo = UNetMemo(net)
    a, b = torch.randn(2, 3), torch.randn(2, 3)
    memo.start("first")
    assert torch.equal(net(a, 5, scale=2.0)[0], 2 * a + 5) and torch.equal(net(a.clone(), 5, scale=2.0)[0], 2 * a + 5)
    assert CountingNet.calls == 1
    assert torch.equal(net(b, 5)[0], b + 5) and torch.equal(net(a, 6)[0], a + 6)  # other noise, other step
    assert CountingNet.calls == 3
    memo.start("first")
    net(a, 5, scale=2.0)
    assert CountingNet.calls == 3
    memo.start("second")  # another prompt or face: the same noise would need a different answer
    assert torch.equal(net(a, 5, scale=3.0)[0], 3 * a + 5) and CountingNet.calls == 4


def test_matched_runs_get_faster_but_not_different():
    from portrait_fk.generate import SteerConfig, steer
    from portrait_fk.memo import UNetMemo

    pipe = tiny_pipeline()
    methods = [SteerConfig.for_steps(10, lmbda=50.0), SteerConfig.for_steps(10, potential_type="diff", ess_target=1.5), SteerConfig.for_steps(10, use_smc=False)]
    run = lambda cfg: steer(pipe, "a photo", brightness, cfg, seed=4, negative_prompt=None)
    separate = [run(cfg) for cfg in methods]

    real, calls = pipe.unet.forward, []
    pipe.unet.forward = lambda *a, **k: calls.append(1) or real(*a, **k)
    pipe.memo = UNetMemo(pipe.unet)
    pipe.memo.start("group")
    shared = [run(cfg) for cfg in methods]
    assert len(calls) <= 10 + 2 * 6  # first check after step 3: the first four of ten steps are computed once
    for (a, _), (b, tracer) in zip(separate, shared):
        assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    assert pipe.memo.saved_seconds > 0
