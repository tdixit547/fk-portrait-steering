"""
End-to-end plumbing test on CPU with a tiny random SD pipeline (~5 MB download):
vendored FK pipeline -> our reward registry -> TracedFKD -> steer() -> trace.json.
Image quality is meaningless here; only the wiring is checked.
"""

import json

import numpy as np
import pytest

pytest.importorskip("diffusers")

TINY_SD = "hf-internal-testing/tiny-stable-diffusion-torch"


def tiny_pipeline():
    """A tiny Stable Diffusion with random weights, set to very small pictures to keep the tests fast."""
    from portrait_fk.vendor import load_pipeline

    try:
        p = load_pipeline(TINY_SD, device="cpu")
    except FileNotFoundError as e:  # vendored repo missing
        pytest.skip(str(e))
    except OSError as e:  # offline
        pytest.skip(f"cannot download {TINY_SD}: {e}")
    p.unet.register_to_config(sample_size=16)
    return p


@pytest.fixture(scope="module")
def pipe():
    return tiny_pipeline()


def brightness(images, prompts):
    return [float(np.asarray(im, dtype=np.float32).mean() / 255.0) for im in images]


class TwoTerm:
    """Minimal composite-style reward exposing last_components, like CompositeReward."""

    def __init__(self):
        self.last_components = {}

    def __call__(self, images, prompts):
        b = brightness(images, prompts)
        red = [float(np.asarray(im, dtype=np.float32)[..., 0].mean() / 255.0) for im in images]
        self.last_components = {"brightness": b, "red": red}
        return [x + y for x, y in zip(b, red)]


def test_steer_end_to_end(pipe, tmp_path):
    from portrait_fk.generate import SteerConfig, steer

    cfg = SteerConfig(num_particles=4, time_steps=10, resample_frequency=2, resampling_t_start=2,
                      resampling_t_end=8, lmbda=50.0, adaptive_resampling=False, guidance_scale=3.0)
    images, tracer = steer(pipe, "a photo", TwoTerm(), cfg, seed=0, negative_prompt=None, out_dir=str(tmp_path))

    assert len(images) == 4
    data = json.loads((tmp_path / "trace.json").read_text())
    assert [s["sampling_idx"] for s in data["steps"]] == [2, 4, 6, 8, 9]
    for s in data["steps"]:
        assert len(s["parents"]) == 4 and all(0 <= p < 4 for p in s["parents"])
        assert set(s["candidates"][0]["components"]) == {"brightness", "red"}
        assert (tmp_path / s["candidates"][0]["thumb"]).exists()
    final = data["meta"]["final"]
    assert len(final) == 4 and "reward/brightness" in final[0]["scores"]
    assert data["meta"]["config"]["num_particles"] == 4


def test_baseline_has_no_steps(pipe, tmp_path):
    from portrait_fk.generate import SteerConfig, steer

    cfg = SteerConfig(num_particles=3, time_steps=5, use_smc=False)
    images, tracer = steer(pipe, "a photo", brightness, cfg, negative_prompt=None, out_dir=str(tmp_path))
    assert len(images) == 3 and tracer.steps == []
    assert len(tracer.meta["final"]) == 3


def test_same_seed_is_deterministic(pipe):
    from portrait_fk.generate import SteerConfig, steer

    cfg = SteerConfig(num_particles=4, time_steps=6, resample_frequency=1, resampling_t_start=1,
                      resampling_t_end=5, adaptive_resampling=False, lmbda=20.0)
    a, ta = steer(pipe, "a photo", brightness, cfg, seed=3, negative_prompt=None)
    b, tb = steer(pipe, "a photo", brightness, cfg, seed=3, negative_prompt=None)
    assert [s["parents"] for s in ta.steps] == [s["parents"] for s in tb.steps]
    assert np.array_equal(np.asarray(a[0]), np.asarray(b[0]))


def test_steering_happens_where_the_model_is(pipe, monkeypatch):
    """A model on the CPU has to be steered there, also on a computer with a graphics card."""
    from portrait_fk.generate import SteerConfig, steer

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    cfg = SteerConfig.for_steps(5, num_particles=3, lmbda=50.0, adaptive_resampling=False)
    assert len(steer(pipe, "a photo", brightness, cfg, negative_prompt=None)[0]) == 3
