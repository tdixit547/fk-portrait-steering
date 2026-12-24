"""CPU-only tests for TracedFKD genealogy. No diffusion model or GPU needed."""

import json

import pytest
import torch

from portrait_fk.tracing import RunTracer, TracedFKD, lineage_roots


def make_fkd(tracer, n=8, potential="diff", adaptive=False, lmbda=10.0, steps=10):
    # images are (N, 3, 8, 8) in [-1, 1]; reward = brightness, so bright particles should win
    return TracedFKD(
        potential_type=potential,
        lmbda=lmbda,
        num_particles=n,
        adaptive_resampling=adaptive,
        resample_frequency=3,
        resampling_t_start=2,
        resampling_t_end=8,
        time_steps=steps,
        reward_fn=lambda imgs: imgs.mean(dim=(1, 2, 3)),
        device=torch.device("cpu"),
        tracer=tracer,
    )


def run_toy(fkd, n=8, steps=10, seed=0):
    torch.manual_seed(seed)
    x = torch.rand(n, 3, 8, 8) * 2 - 1
    for i in range(steps):
        x = (x + 0.05 * torch.randn_like(x)).clamp(-1, 1)  # stochastic step, like DDIM eta>0
        x, _ = fkd.resample(sampling_idx=i, latents=x, x0_preds=x)
    return x


def test_records_only_resampling_steps():
    tracer = RunTracer()
    fkd = make_fkd(tracer)
    run_toy(fkd)
    assert [s["sampling_idx"] for s in tracer.steps] == [2, 5, 8, 9]
    assert tracer.meta["resampling_steps"] == [2, 5, 8, 9]


def test_parents_match_latents():
    """The latent in slot i after resampling must equal candidate parents[i] before it."""
    tracer = RunTracer()
    fkd = make_fkd(tracer)
    x = torch.randn(8, 3, 8, 8).clamp(-1, 1)
    out, _ = fkd.resample(sampling_idx=2, latents=x, x0_preds=x)
    parents = tracer.steps[0]["parents"]
    for i, p in enumerate(parents):
        assert torch.equal(out[i], x[p])


def test_high_lambda_favours_high_reward():
    tracer = RunTracer()
    fkd = make_fkd(tracer, lmbda=200.0)
    x = torch.full((8, 3, 8, 8), -0.5)
    x[3] = 0.9  # one clearly best particle
    fkd.resample(sampling_idx=2, latents=x, x0_preds=x)
    assert set(tracer.steps[0]["parents"]) == {3}


def test_adaptive_skips_when_ess_high():
    tracer = RunTracer()
    fkd = make_fkd(tracer, adaptive=True)
    x = torch.zeros(8, 3, 8, 8)  # equal rewards -> ESS = N -> no resampling
    out, _ = fkd.resample(sampling_idx=2, latents=x, x0_preds=x)
    step = tracer.steps[0]
    assert not step["resampled"]
    assert step["parents"] == list(range(8))
    assert step["ess"] == pytest.approx(8.0)


def test_weights_normalised_and_finite():
    tracer = RunTracer()
    run_toy(make_fkd(tracer, potential="max", lmbda=1000.0))  # forces exp overflow -> clamp
    for s in tracer.steps:
        w = [c["weight"] for c in s["candidates"]]
        assert sum(w) == pytest.approx(1.0, abs=1e-5)
        assert all(0 <= v <= 1 for v in w)


def test_lineage_roots():
    trace = {"steps": [{"parents": [0, 0, 2, 3]}, {"parents": [1, 1, 3, 2]}]}
    # final slot 0 <- step1 cand 1 <- step0 cand 0
    assert lineage_roots(trace) == [0, 0, 3, 2]


def test_components_and_files(tmp_path):
    from PIL import Image

    tracer = RunTracer(out_dir=str(tmp_path))
    tracer.component_source = lambda: {"identity": [0.1] * 4, "diversity": [-0.5] * 4}
    run_toy(make_fkd(tracer, n=4), n=4)
    tracer.record_final([Image.new("RGB", (16, 16))] * 4, {"reward": [1, 2, 3, 4]})
    tracer.save()

    data = json.loads((tmp_path / "trace.json").read_text())
    assert data["steps"][0]["candidates"][0]["components"] == {"identity": 0.1, "diversity": -0.5}
    assert (tmp_path / data["steps"][0]["candidates"][0]["thumb"]).exists()
    assert (tmp_path / data["meta"]["final"][3]["image"]).exists()


@pytest.mark.parametrize("potential", ["max", "add", "diff", "rt"])
def test_matches_vendored_fkd(potential):
    """Same seed -> same resampling decisions as the official FKD class."""
    vendor = pytest.importorskip("portrait_fk.vendor")
    try:
        vendor.setup()
        from fkd_class import FKD
    except (FileNotFoundError, ImportError):
        pytest.skip("vendored repo not present")

    kw = dict(potential_type=potential, lmbda=5.0, num_particles=8, adaptive_resampling=False,
              resample_frequency=3, resampling_t_start=2, resampling_t_end=8, time_steps=10,
              reward_fn=lambda imgs: imgs.mean(dim=(1, 2, 3)), device=torch.device("cpu"))
    a, b = run_toy(FKD(**kw)), run_toy(TracedFKD(**kw, tracer=RunTracer()))
    assert torch.equal(a, b)
