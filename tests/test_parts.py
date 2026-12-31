"""Two parents: another light for unfinished pictures, measuring where each judge looks, and judging every face in the best light."""

import numpy as np
import pytest
import torch

from portrait_fk.parts import PartTable, Unfinished, best_cut, coarse, fit_parts, mix
from portrait_fk.tracing import RunTracer, TracedFKD


def close(x, y):
    return torch.allclose(x, y, atol=1e-5)


def test_child_takes_the_coarse_part_of_one_and_the_rest_of_the_other():
    a, b = torch.randn(2, 4, 16, 16)
    child = mix(a, b, 3)
    assert close(coarse(child, 3), coarse(a, 3)) and close(child - coarse(child, 3), b - coarse(b, 3))
    assert close(mix(b, b, 3), b) and close(mix(a, b, 16), a)  # same parent twice; everything is "coarse"
    flat = torch.full((4, 16, 16), 2.0)
    assert close(coarse(flat, 1), flat)  # the coarsest frequency is the average brightness


def test_mixing_two_noises_gives_ordinary_noise():
    """Otherwise the denoiser would meet an input it has never seen."""
    torch.manual_seed(0)
    a, b = torch.randn(2, 40000, 8, 8)
    noise = mix(a, b, 3).reshape(40000, -1)
    covariance = noise.T @ noise / 40000
    assert (covariance - torch.eye(64)).abs().max() < 0.04


def test_a_remembered_picture_can_be_used_at_a_later_moment():
    clean, noise = torch.randn(2, 4, 8, 8)
    seen = Unfinished.of(0.6 * clean + 0.8 * noise, clean, signal=0.6)
    assert close(seen.at(0.6), 0.6 * clean + 0.8 * noise)
    assert close(seen.at(0.8), 0.8 * clean + 0.6 * noise)  # the same picture, further on


def test_signal_matches_the_scheduler():
    """The amount of clean picture left in the latents after a step, as the DDIM scheduler itself mixes them."""
    diffusers = pytest.importorskip("diffusers")
    from portrait_fk.generate import signal_after

    sched = diffusers.DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, steps_offset=1, set_alpha_to_one=False)
    sched.set_timesteps(30)
    x, zero = torch.randn(1, 4, 8, 8), torch.zeros(1, 4, 8, 8)
    for step in (3, 18, 28, 29):  # without any noise, what is left after the step is just signal x clean picture
        out = sched.step(zero, sched.timesteps[step], x, eta=0.0)
        assert torch.allclose(out.prev_sample, signal_after(sched, step) * out.pred_original_sample, atol=1e-4)


def watched_run(rng, share, cost, n=4):
    """A watched run with one swap test, for judges with known habits."""
    final = {k: rng.normal(size=n) for k in share}
    light, rest = [(i + 1) % n for i in range(n)], list(range(n))
    child = {k: [final[k][b] + share[k] * (final[k][a] - final[k][b]) + cost[k] + 0.02 * rng.normal() for a, b in zip(light, rest)] for k in share}
    last_check = {"candidates": [{"components": {k: float(v[i]) for k, v in final.items()}} for i in range(n)]}
    return {"steps": [last_check], "meta": {"swap_tests": [{"cut": 4, "light": light, "rest": rest, "components": child}]}}


def test_swap_tests_reveal_where_each_judge_looks():
    rng = np.random.default_rng(0)
    share, cost = {"light": 0.95, "face": 0.0, "taste": 0.4}, {"light": 0.0, "face": -0.1, "taste": -0.3}
    table = fit_parts([watched_run(rng, share, cost) for _ in range(100)])[4]
    assert table.share == pytest.approx(share, abs=0.02) and table.cost == pytest.approx(cost, abs=0.02)
    weights = {"light": 1.0, "face": 2.0, "taste": 1.0}
    assert table.total_cost(weights) == pytest.approx(-0.5, abs=0.05)
    parts = table.split({"light": [1.0, 0.0], "face": [0.0, 1.0], "taste": [0.0, 0.0]}, weights)
    assert parts["light"] == pytest.approx([0.95, 0.0], abs=0.05) and parts["rest"] == pytest.approx([0.05, 2.0], abs=0.05)


def test_a_new_judge_looks_where_the_one_with_the_same_eyes_does():
    table = PartTable(1, {"lighting": 0.7, "quality": 0.0}, {"lighting": 0.0, "quality": -0.1}).also_for({"taste": "lighting"})
    split = table.split({"taste": [1.0, 2.0], "quality": [5.0, 6.0]}, {"taste": 10.0, "quality": 1.0})
    assert split["light"] == pytest.approx([7.0, 14.0]) and split["rest"] == pytest.approx([8.0, 12.0])
    assert table.total_cost({"taste": 10.0, "quality": 1.0}) == pytest.approx(-0.1)  # what mixing costs it is unknown, so it isn't counted


def test_advantage_counts_only_children_worth_their_cost():
    scores = [{"light": [3.0, 0.0], "face": [0.0, 2.0]}]
    weights = {"light": 1.0, "face": 1.0}
    free = PartTable(4, {"light": 1.0, "face": 0.0}, {"light": 0.0, "face": 0.0})
    dear = PartTable(4, free.share, {"light": 0.0, "face": -9.0})
    assert free.advantage(scores, weights) == pytest.approx(2.0)  # light 3 + face 2, instead of the best single image's 3
    assert dear.advantage(scores, weights) == 0


def resampler(per_step, cost=0.0, n=4, **options):
    """A resampler whose judges give fixed scores per part, one dict per step."""
    tracer = RunTracer()
    tracer.component_source = lambda: {"any": [0.0] * n}
    return TracedFKD(
        potential_type="diff", lmbda=1.0, num_particles=n, adaptive_resampling=True, resample_frequency=1, resampling_t_start=0,
        resampling_t_end=3, time_steps=5, reward_fn=lambda x: torch.zeros(n), device=torch.device("cpu"), tracer=tracer, signal=lambda step: 0.5,
        predict_final=lambda step, components: per_step[step], cut=2, mixing_cost=cost, ess_target=1.5, **options,
    )


def select(scores, cost=0.0):
    """One check. Returns the step's record, the unfinished pictures and the children."""
    fkd = resampler([scores], cost)
    x, clean = torch.randn(2, 4, 4, 8, 8)
    children, _ = fkd.resample(sampling_idx=0, latents=x, x0_preds=clean)
    return fkd.tracer.steps[0], x, children


def test_everyone_gets_the_good_light_and_no_face_is_lost():
    """While nobody can judge the faces, choosing the light must not throw any of them away."""
    step, x, children = select({"light": [0.0, 0.0, 9.0, 0.0], "rest": [0.0] * 4})
    assert step["resampled"] and step["parents"] == [0, 1, 2, 3]
    assert step["light_from"] == [[0, 2], [0, 2], None, [0, 2]]  # None: number 2 has this light already
    for child, rest in zip(children, x):
        assert close(child, mix(x[2], rest, 2))


def test_best_light_and_best_face_come_together():
    torch.manual_seed(0)
    both = 0
    for _ in range(20):
        step, x, children = select({"light": [9.0, 0.0, 0.0, 0.0], "rest": [0.0, 9.0, 0.0, 0.0]})
        for child, second, face in zip(children, step["light_from"], step["parents"]):
            assert second == (None if face == 0 else [0, 0]) and close(child, mix(x[0], x[face], 2))
            both += face == 1
    assert both > 50  # most of the 80 children


def test_a_foreign_light_must_be_worth_what_mixing_costs():
    step, *_ = select({"light": [0.0, 1.0, 3.0, 2.5], "rest": [0.0] * 4}, cost=-1.0)
    assert all(second == (None if face in (2, 3) else [0, 2]) for second, face in zip(step["light_from"], step["parents"]))


def two_checks(first, second, **options):
    """Two checks of one run. Returns both records, the light's picture as remembered from the first, and what went in and came out at the second."""
    fkd = resampler([first, second], swap_from=1, **options)
    x, clean, later, later_clean = torch.randn(4, 4, 4, 8, 8)
    children, _ = fkd.resample(sampling_idx=0, latents=x, x0_preds=clean)
    assert torch.equal(children, x[fkd.tracer.steps[0]["parents"]]) and fkd.tracer.steps[0]["light_from"] == [None] * 4  # too early
    children, _ = fkd.resample(sampling_idx=1, latents=later, x0_preds=later_clean)
    return *fkd.tracer.steps, x, later, children


def test_a_good_light_is_remembered_even_if_its_owner_is_dropped():
    torch.manual_seed(0)
    dropped = 0
    for _ in range(20):
        one, two, x, later, children = two_checks({"light": [0.0, 0.0, 9.0, 0.0], "rest": [20.0, 0.0, 0.0, 0.0]}, {"light": [0.0] * 4, "rest": [20.0] * 4})
        if 2 not in one["parents"]:
            dropped += 1
            assert two["light_from"] == [[0, 2]] * 4
            for child, slot in zip(children, two["parents"]):
                assert close(child, mix(x[2], later[slot], 2))
    assert dropped > 0


def test_a_living_owner_knows_better_than_the_memory():
    """At the second check the first favourite turns out to be ordinary, so its old score must not count any more."""
    one, two, _, later, children = two_checks({"light": [0.0, 0.0, 9.0, 0.0], "rest": [0.0] * 4}, {"light": [0.0, 5.0, 1.0, 0.0], "rest": [0.0] * 4})
    assert one["parents"] == [0, 1, 2, 3]
    assert all(second == (None if face == 1 else [1, 1]) for second, face in zip(two["light_from"], two["parents"]))
    assert all(close(child, mix(later[1], later[face], 2)) for child, face in zip(children, two["parents"]))


def test_the_light_of_a_given_picture_goes_to_everyone():
    """Whatever mixing costs, and the judges only choose among faces."""
    given = Unfinished(*torch.randn(2, 4, 8, 8))
    scores = {"light": [0.0, 0.0, 9.0, 0.0], "rest": [0.0, 20.0, 0.0, 0.0]}
    one, two, _, later, children = two_checks(scores, scores, cost=-50.0, given_light=given)
    chance = [c["weight"] for c in one["candidates"]]
    assert chance[1] > chance[0] == chance[2] == chance[3]  # the good light of number 2 is no advantage any more
    assert two["light_from"] == ["given"] * 4
    assert all(close(child, mix(given.at(0.5), later[face], 2)) for child, face in zip(children, two["parents"]))


def test_when_mixing_is_too_expensive_whole_portraits_are_selected():
    light, rest = [0.0, 0.5, 2.0, 0.0], [0.3, 0.0, 0.1, 0.9]
    torch.manual_seed(3)
    apart, _, children = select({"light": light, "rest": rest}, cost=-9.0)
    torch.manual_seed(3)
    whole, _, same_children = select({"all": [a + b for a, b in zip(light, rest)]})
    assert apart["parents"] == whole["parents"] and apart["light_from"] == [None] * 4 and torch.equal(children, same_children)


def test_a_broken_score_never_gives_its_light():
    step, *_ = select({"light": [float("nan"), 1.0, 0.0, 0.0], "rest": [0.0] * 4})
    assert all(second == (None if face == 1 else [0, 1]) for second, face in zip(step["light_from"], step["parents"]))
    assert all(torch.isfinite(torch.tensor([c["weight"] for c in step["candidates"]])))


def test_toy_world_measures_its_own_anatomy():
    """In the toy world the first 4 numbers are the light. The swap tests must find that out by themselves."""
    pytest.importorskip("diffusers")
    from portrait_fk.eval.experiment import IMPORTANCE, STEADY
    from portrait_fk.generate import SteerConfig, steer
    from portrait_fk.toy import ToyWorld
    from portrait_fk.trust import balanced_weights, fit_trust

    world = ToyWorld(2, 1, leak=0.05)
    reward = lambda weights: world.reward("person0", 0, weights)
    watch = SteerConfig(watch=True, swap_tests=(1, 2, 4))
    traces = [steer(world.pipe, "x", reward(IMPORTANCE), watch, seed=s)[1].to_dict() for s in range(20)]
    weights = balanced_weights(traces, IMPORTANCE)
    too_little, right, too_much = (fit_parts(traces)[cut] for cut in (1, 2, 4))
    assert too_little.share["lighting"] < 0.6  # one number is only a piece of the light
    assert right.share["lighting"] > 0.9 and right.share["quality"] < 0.2 and right.share["identity"] < 0.2
    assert too_much.share["quality"] > 0.6  # 16 numbers take most of the quality along
    table = best_cut(traces, weights)
    assert table.cut in (2, 4)

    cfg = SteerConfig(**STEADY)
    _, tracer = steer(world.pipe, "x", reward(weights), cfg, seed=100, trust=fit_trust(traces), parts=table)
    late = [any(s["light_from"]) for s in tracer.steps[:-1] if s["sampling_idx"] >= 0.6 * cfg.time_steps]
    assert any(late) and not any(any(s["light_from"]) for s in tracer.steps[:-1] if s["sampling_idx"] < 0.6 * cfg.time_steps)
    assert tracer.meta["parts"]["cut"] == table.cut
    with pytest.raises(ValueError, match="needs trust"):
        steer(world.pipe, "x", reward(weights), cfg, parts=table)
    with pytest.raises(ValueError, match="needs parts"):
        steer(world.pipe, "x", reward(weights), cfg, trust=fit_trust(traces), given_light=torch.zeros(52))
