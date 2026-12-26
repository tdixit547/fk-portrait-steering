"""
The real-portrait experiment (GpuWorld) on a laptop: the actual pipeline, FaceID wiring, rewards,
judges, experiment and report, with a tiny random SD model and stand-ins for the big scorers.
"""

import csv
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("diffusers")
pytest.importorskip("peft")

from tests.test_faceid import random_faceid_state_dict  # noqa: E402
from tests.test_integration import tiny_pipeline  # noqa: E402


def embed(image, dim, seed):
    """A fixed random projection of the pixels: similar pictures get similar embeddings."""
    pixels = np.asarray(image.convert("RGB").resize((8, 8)), dtype=np.float32).ravel() / 255 - 0.5
    e = np.random.default_rng(seed).normal(size=(dim, pixels.size)) @ pixels
    return (e / np.linalg.norm(e)).astype(np.float32)


class StandInFaces:
    def __init__(self, seed):
        self.seed = seed

    def __call__(self, *_):
        return self

    def embed(self, image):
        return embed(image, 512, self.seed)


class StandInClip:
    def __init__(self, *_, **__):
        pass

    def images(self, images):
        return torch.from_numpy(np.stack([embed(im, 32, 7) for im in images]))


@pytest.fixture(scope="module")
def pipe():
    return tiny_pipeline()


@pytest.fixture
def small_world(pipe, monkeypatch, tmp_path):
    from portrait_fk import faceid, rewards, vendor
    from portrait_fk.rewards import identity, vibe

    adapter = random_faceid_state_dict(pipe.unet)
    real_loader = faceid.load_faceid_adapter
    monkeypatch.setattr(vendor, "load_pipeline", lambda: pipe)
    monkeypatch.setattr(faceid, "load_faceid_adapter", lambda p: real_loader(p, state_dict=adapter))
    monkeypatch.setattr(faceid, "FaceAnalyzer", StandInFaces(1))
    monkeypatch.setattr(identity, "FaceAnalyzer", StandInFaces(1))
    monkeypatch.setattr(identity, "FaceNetAnalyzer", StandInFaces(2))
    monkeypatch.setattr(vibe, "ClipEncoder", StandInClip)
    red = lambda images, prompts: [float(np.asarray(im, dtype=np.float32)[..., 0].mean() / 255) for im in images]
    monkeypatch.setitem(rewards._REGISTRY, "PickScore", red)
    monkeypatch.setitem(rewards._REGISTRY, "ImageReward", red)

    faces = tmp_path / "faces"
    faces.mkdir()
    for i in range(2):
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(faces / f"face{i}.png")
    return tmp_path, str(faces)


def test_real_experiment_from_faces_to_report(small_world, pipe, capsys):
    from portrait_fk.eval import experiment, report

    tmp, faces = small_world
    out = str(tmp / "out")
    experiment.main(["--out", out, "--faces", faces, "--max-faces", "2", "--max-prompts", "1", "--seeds", "1", "--pool", "1", "--time-steps", "10"])
    printed = capsys.readouterr().out
    assert "0 images left" in printed and "The default experiment has 1,536 images: about" in printed

    with open(os.path.join(out, "images.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * (1 + 3) * 4
    assert all(r[f"{who}_{k}"] not in ("", "nan") for r in rows for who in ("steer", "judge") for k in ("identity", "lighting", "quality"))
    assert all(0 < float(r["check_seconds"]) < float(r["wall_seconds"]) for r in rows)
    assert os.path.exists(os.path.join(out, "runs", "trust", "face1", "p0", "s0", "final", "03.png"))

    num = report.main(out)
    page = open(os.path.join(out, "RESULTS.md"), encoding="utf-8").read()
    assert not num["toy"] and num["examples"] and "Toy" not in page and "time per run of 4 images" in page
    json.dumps(num, allow_nan=False)
    steer_a_new_face(out, pipe)


def steer_a_new_face(out, pipe):
    """Section 5 of the notebook: trust measured in the experiment, used on someone who wasn't in it."""
    from glob import glob

    from portrait_fk.eval.experiment import IMPORTANCE, METHODS
    from portrait_fk.faceid import faceid_embeds
    from portrait_fk.generate import SteerConfig, steer
    from portrait_fk.rewards.composite import build_portrait_reward
    from portrait_fk.tracing import load_trace
    from portrait_fk.trust import balanced_weights, fit_trust

    plain = [load_trace(p) for p in glob(f"{out}/runs/plain/**/trace.json", recursive=True)]
    assert len(plain) == 2
    trust, weights = fit_trust(plain), balanced_weights(plain, IMPORTANCE)
    face = Image.fromarray(np.random.default_rng(9).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    reward = build_portrait_reward(reference_face=face, light={"warmth": 25, "brightness": 55}, weights={**weights, "diversity": 0})
    images, tracer = steer(pipe, "a portrait", reward, SteerConfig.for_steps(10, **METHODS["trust"]), trust=trust, seed=0,
                           ip_adapter_image_embeds=faceid_embeds(face, pipe))
    assert len(images) == 4 and all("trust" in s for s in tracer.steps[:-1])
    assert set(reward.last_components) == {"identity", "lighting", "quality"}


def test_one_face_is_refused_before_any_work(small_world):
    from portrait_fk.eval import experiment

    tmp, faces = small_world
    os.remove(os.path.join(faces, "face1.png"))
    with pytest.raises(SystemExit, match="at least 2 faces"):
        experiment.main(["--out", str(tmp / "out"), "--faces", faces])
