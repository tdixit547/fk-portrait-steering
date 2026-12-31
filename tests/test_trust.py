"""Trust curves, steady selection pressure, and the watch mode they are fitted on."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from portrait_fk.tracing import RunTracer, TracedFKD, weights_for_ess
from portrait_fk.trust import TrustTable, balanced_weights, fit_trust, within_run_sd


def fake_watch_run(rng, n=8, step=10):
    """One run with a judge that sees early ('light') and one whose early score is pure noise ('face')."""
    final = {"light": rng.normal(size=n), "face": 0.01 * rng.normal(size=n), "diversity": rng.normal(size=n)}
    offset = rng.normal()  # differs between runs, and must not matter
    early = {"light": 2 * final["light"] + offset, "face": rng.normal(size=n), "diversity": final["diversity"]}
    return {
        "steps": [{"sampling_idx": step, "resampled": False,
                   "candidates": [{"components": {k: float(v[i]) for k, v in early.items()}} for i in range(n)]}],
        "meta": {"final": [{"scores": {"reward": 0.0, **{f"reward/{k}": float(v[i]) for k, v in final.items()}}} for i in range(n)]},
    }


@pytest.fixture(scope="module")
def runs():
    rng = np.random.default_rng(0)
    return [fake_watch_run(rng) for _ in range(50)]


def test_trust_finds_who_can_see(runs):
    table = fit_trust(runs)
    light, face = table.steps[10]["light"], table.steps[10]["face"]
    assert light["slope"] == pytest.approx(0.5) and light["corr"] == pytest.approx(1.0)  # scores twice too large, order right
    assert 0 <= face["slope"] < 0.01 and abs(face["corr"]) < 0.2
    assert "diversity" not in table.steps[10]

    assert TrustTable.from_dict(json.loads(json.dumps(asdict(table)))) == table  # it can be saved and loaded


def test_untrusted_judge_loses_its_vote(runs):
    """The image the blind judge loves must not win over the one the seeing judge prefers."""
    table, weights = fit_trust(runs), balanced_weights(runs, {"light": 1.0, "face": 1.0})
    early = {"light": [1.0, 0.0], "face": [0.0, 3.0]}
    total = lambda c: sum(weights[k] * np.array(c[k]) for k in weights)
    assert total(early).argmax() == 1 and total(table.predict(10, early)).argmax() == 0
    with pytest.raises(KeyError):
        table.predict(11, early)


def test_a_new_judge_is_believed_like_the_one_with_the_same_eyes(runs):
    trust = fit_trust(runs)
    old, new = list(trust.steps[min(trust.steps)])[0], "somebody's taste"
    early = {old: [0.0, 1.0, 3.0], new: [0.0, 1.0, 3.0]}
    for step in trust.steps:
        predicted = trust.also_for({new: old}).predict(step, early)
        assert np.diff(predicted[new]) == pytest.approx(np.diff(predicted[old]))
    assert new not in trust.steps[step]  # the measured table stays as it is


def test_trust_refuses_steered_runs(runs):
    bad = {**runs[0], "steps": [{**runs[0]["steps"][0], "resampled": True}]}
    with pytest.raises(ValueError):
        fit_trust([bad])


def test_balanced_weights_undo_the_judges_scales(runs):
    w = balanced_weights(runs, {"light": 1.0, "face": 1.0})
    assert w["face"] / w["light"] == pytest.approx(100, rel=0.15)  # 'face' scores vary 100 times less
    finals = [{k: np.array([f["scores"][f"reward/{k}"] for f in t["meta"]["final"]]) for k in w} for t in runs]
    assert within_run_sd([sum(w[k] * f[k] for k in w) for f in finals]) == pytest.approx(1.0)


@pytest.mark.parametrize("spread", [0.01, 1.0, 100.0])
def test_steady_pressure_does_not_depend_on_the_scale(spread):
    scores = spread * torch.tensor([0.0, 1.0, 2.0, 4.0])
    weights, strength = weights_for_ess(scores, target=1.5, max_strength=1e6)
    assert 1 / weights.pow(2).sum().item() == pytest.approx(1.5, abs=0.01)
    assert strength * spread == pytest.approx(weights_for_ess(scores / spread, 1.5, 1e6)[1], rel=0.01)


def test_steady_pressure_is_capped_when_scores_barely_differ():
    weights, strength = weights_for_ess(torch.tensor([0.0, 0.001, 0.002, 0.003]), target=1.5, max_strength=20)
    assert strength == 20 and weights.max() < 0.27  # nearly equal chances


def make(tracer, **kw):
    return TracedFKD(potential_type="diff", lmbda=10.0, num_particles=4, adaptive_resampling=True, resample_frequency=2,
                     resampling_t_start=2, resampling_t_end=6, time_steps=9, reward_fn=lambda x: x.mean(dim=(1, 2, 3)),
                     device=torch.device("cpu"), tracer=tracer, **kw)


def test_steady_compares_with_the_last_selection_and_never_resamples_at_the_end():
    tracer = RunTracer()
    fkd = make(tracer, ess_target=1.5)
    flat = lambda *v: torch.tensor(v).view(4, 1, 1, 1).expand(4, 3, 2, 2).clone()
    x = flat(0.0, 0.0, 0.0, 0.0)
    fkd.resample(sampling_idx=2, latents=x, x0_preds=x)  # all equal: nothing to select
    assert not tracer.steps[0]["resampled"] and torch.equal(fkd.base, torch.zeros(4))
    x = flat(0.0, 0.1, 0.2, 5.0)
    out, _ = fkd.resample(sampling_idx=4, latents=x, x0_preds=x)
    assert tracer.steps[1]["resampled"] and tracer.steps[1]["ess"] == pytest.approx(1.5, abs=0.01)
    assert torch.equal(fkd.base, out.mean(dim=(1, 2, 3)))  # the new reference
    x = flat(0.0, 0.0, 0.0, 9.0)
    fkd.resample(sampling_idx=8, latents=x, x0_preds=x)
    assert not tracer.steps[2]["resampled"] and tracer.steps[2]["parents"] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        TracedFKD(potential_type="max", lmbda=1.0, num_particles=4, adaptive_resampling=True, resample_frequency=1, resampling_t_start=0,
                  resampling_t_end=1, time_steps=2, reward_fn=None, ess_target=1.5)


def test_watching_changes_nothing():
    """A watched run must give exactly the images of an unsteered run: it is the baseline."""
    pytest.importorskip("diffusers")
    from portrait_fk.generate import SteerConfig, steer
    from portrait_fk.toy import ToyWorld

    world = ToyWorld(2, 1)
    reward = world.reward("person0", 0, {"identity": 1.0, "lighting": 1.0, "quality": 1.0, "diversity": 1.0})
    watched, tracer = steer(world.pipe, "x", reward, SteerConfig(watch=True), seed=5)
    plain, _ = steer(world.pipe, "x", reward, SteerConfig(use_smc=False), seed=5)
    assert len(tracer.steps) == 7 and not any(s["resampled"] for s in tracer.steps)
    assert all(torch.equal(a.vec, b.vec) for a, b in zip(watched, plain))
    # and what the judges saw at the last step is the finished image, up to the sampler's last trace of noise
    last = [c["components"]["lighting"] for c in tracer.steps[-1]["candidates"]]
    assert last == pytest.approx([f["scores"]["reward/lighting"] for f in tracer.meta["final"]], abs=0.02)


def test_trust_changes_who_wins_during_steering():
    """steer() must select on the translated scores, and record both kinds."""
    pytest.importorskip("diffusers")
    from portrait_fk.generate import SteerConfig, steer
    from portrait_fk.toy import ToyWorld

    world = ToyWorld(2, 1)
    reward = world.reward("person0", 0, {"identity": 1.0, "lighting": 1.0})
    blind = {"slope": 0.0, "intercept": 0.0, "corr": 0.0}
    clear = {"slope": 1.0, "intercept": 0.0, "corr": 1.0}
    cfg = SteerConfig(potential_type="diff", ess_target=1.5)
    table = TrustTable({s: {"identity": blind, "lighting": clear} for s in range(15, 41, 5)}, {})
    _, tracer = steer(world.pipe, "x", reward, cfg, seed=1, trust=table)
    first = tracer.steps[0]
    light = [c["components"]["lighting"] for c in first["candidates"]]
    assert [c["effective_reward"] for c in first["candidates"]] == pytest.approx(light, abs=1e-5)
    assert [c["reward"] for c in first["candidates"]] != pytest.approx(light, abs=1e-3)
    assert first["trust"] == {"identity": 0.0, "lighting": 1.0} and first["strength"] > 0
    assert np.argmax([c["weight"] for c in first["candidates"]]) == np.argmax(light)
