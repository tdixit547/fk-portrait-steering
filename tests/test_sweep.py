"""Sweep -> CSV -> resume -> analysis on the tiny SD model, with light stand-ins for the scoring models."""

import csv
import json
import sys

import numpy as np
import pytest

pytest.importorskip("diffusers")
from PIL import Image  # noqa: E402

from tests.test_integration import TINY_SD  # noqa: E402


def channel(c):
    return lambda images, prompts=None: [float(np.asarray(im, float)[..., c].mean() / 255) for im in images]


def test_sweep_resume_and_analysis(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pandas")
    from portrait_fk.eval import analyze, sweep
    from portrait_fk.eval.metrics import Evaluator
    from portrait_fk.rewards.composite import CompositeReward
    from portrait_fk.vendor import load_pipeline

    try:
        pipe = load_pipeline(TINY_SD, device="cpu")
    except OSError as e:
        pytest.skip(str(e))

    class LightEvaluator(Evaluator):
        def __init__(self, **kw):
            import torch

            self.quality_name, self.quality, self.vibe = None, None, None
            self.identity = lambda images: channel(0)(images)
            self.identity.last_face_found = [True]
            self._pairwise = lambda e: torch.zeros(len(e))
            self.clip = type("C", (), {"images": staticmethod(lambda ims: torch.zeros(len(ims), 2))})

    def light_reward(weights=None, **kw):
        return CompositeReward({"identity": channel(0), "diversity": lambda i, p: [-1.0] * len(i)},
                               {"identity": 1.0, "diversity": 0.3} | (weights or {}))

    calls = []
    real_steer = sweep.steer
    monkeypatch.setattr(sweep, "steer", lambda *a, **k: calls.append(1) or real_steer(*a, **k))
    monkeypatch.setattr(sweep, "load_pipeline", lambda **k: pipe)
    monkeypatch.setattr(sweep, "Evaluator", LightEvaluator)
    monkeypatch.setattr(sweep, "build_portrait_reward", light_reward)

    faces = tmp_path / "faces"
    faces.mkdir()
    for i in range(2):
        Image.new("RGB", (32, 32), (i * 90, 0, 0)).save(faces / f"f{i}.png")
    prompts = tmp_path / "p.json"
    prompts.write_text(json.dumps([{"prompt": "a photo", "vibe": "warm"}]))
    out = tmp_path / "out"

    def run(seeds):
        monkeypatch.setattr(sys, "argv", ["sweep", "--faces", str(faces), "--prompts", str(prompts), "--out", str(out),
                                          "--particles", "2", "--div-weights", "0", "0.3", "--time-steps", "5",
                                          "--no-faceid", "--no-quality", "--seeds", *seeds])
        sweep.main()
        with open(out / "results.csv") as f:
            return list(csv.DictReader(f))

    rows = run(["0"])
    assert len(rows) == len(calls) == 2 * 3  # 2 faces x (baseline, FK, FK+diversity)
    rows = run(["0", "1"])  # resume: only the new seed is generated
    assert len(rows) == len(calls) == 12
    assert len({r["run_id"] for r in rows}) == 12
    assert (out / "runs" / rows[0]["run_id"] / "trace.json").exists()

    import pandas as pd

    df = pd.read_csv(out / "results.csv")
    paired = analyze.paired_vs_baseline(df)
    assert set(paired["config"]) == {"fk_n2_l10.0_max_div0.0", "fk_n2_l10.0_max_div0.3"}
    analyze.summarise(df)
    analyze.plot_scaling(df, str(out))
    assert (out / "scaling_selected_identity.png").exists()
