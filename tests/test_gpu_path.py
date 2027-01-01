"""
The real-portrait experiment (RealWorld) from start to finish: the actual pipeline, FaceID wiring,
rewards, judges, experiment and report, with a tiny random SD model and stand-ins for the big scorers.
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


class StandInQuality(StandInClip):
    """Likes red pictures."""

    def __call__(self, images, prompts):
        return [float(np.asarray(im, dtype=np.float32)[..., 0].mean() / 255) for im in images]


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
    for name in ("PickScore", "ImageReward", "Aesthetic"):
        monkeypatch.setitem(rewards._REGISTRY, name, StandInQuality())

    faces = tmp_path / "faces"
    faces.mkdir()
    for i in range(2):
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(faces / f"face{i}.png")
    (faces / "people.json").write_text('{"face0": "a woman with short grey hair"}')
    return tmp_path, str(faces)


def test_real_experiment_from_faces_to_report(small_world, pipe, capsys):
    from portrait_fk.eval import experiment, report

    tmp, faces = small_world
    out = str(tmp / "out")
    experiment.main(["--out", out, "--faces", faces, "--max-faces", "2", "--max-prompts", "1", "--seeds", "1", "--pool", "1", "--time-steps", "10"])
    printed = capsys.readouterr().out
    assert "0 images left" in printed and "The default experiment has 1,920 images: about" in printed

    with open(os.path.join(out, "images.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * (1 + 4) * 4
    assert all(r[f"{who}_{k}"] not in ("", "nan") for r in rows for who in ("steer", "judge") for k in ("identity", "lighting", "quality"))
    assert all(0 < float(r["check_seconds"]) < float(r["wall_seconds"]) for r in rows)
    assert os.path.exists(os.path.join(out, "runs", "two_parents", "face1", "p0", "s0", "final", "03.png"))
    asked = [json.load(open(os.path.join(out, "runs", "two_parents", f"face{i}", "p0", "s0", "trace.json")))["meta"]["prompt"] for i in range(2)]
    assert "photo of a woman with short grey hair in a jacket" in asked[0] and "photo of a person in a jacket" in asked[1]

    num = report.main(out)
    page = open(os.path.join(out, "RESULTS.md"), encoding="utf-8").read()
    assert not num["toy"] and num["examples"] and "Toy" not in page and "time per run of 4 images" in page
    assert set(num["part_curves"]) == {1, 2, 4, 8, 16} and "## Where does each judge look?" in page
    json.dumps(num, allow_nan=False)
    steer_a_new_face(out, pipe)
    capsys.readouterr()
    what_came_after(out, tmp, pipe, capsys)


def steer_a_new_face(out, pipe):
    """Section 5 of the notebook: trust measured in the experiment, used on someone who wasn't in it."""
    from glob import glob

    from portrait_fk.eval.experiment import IMPORTANCE, METHODS
    from portrait_fk.faceid import faceid_embeds
    from portrait_fk.generate import SteerConfig, steer
    from portrait_fk.parts import best_cut
    from portrait_fk.rewards.composite import build_portrait_reward
    from portrait_fk.tracing import load_trace
    from portrait_fk.trust import balanced_weights, fit_trust

    plain = [load_trace(p) for p in glob(f"{out}/runs/plain/**/trace.json", recursive=True)]
    assert len(plain) == 2
    trust, weights = fit_trust(plain), balanced_weights(plain, IMPORTANCE)
    face = Image.fromarray(np.random.default_rng(9).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    reward = build_portrait_reward(reference_face=face, light={"warmth": 25, "brightness": 55}, weights={**weights, "diversity": 0})
    pipe.memo.start("someone new")
    images, tracer = steer(pipe, "a portrait", reward, SteerConfig.for_steps(10, **METHODS["two_parents"]), trust=trust,
                           parts=best_cut(plain, weights), seed=0, ip_adapter_image_embeds=faceid_embeds(face, pipe))
    assert len(images) == 4 and all("trust" in s and "light_from" in s for s in tracer.steps[:-1])
    assert set(reward.last_components) == {"identity", "lighting", "quality"}


def what_came_after(out, tmp, pipe, capsys):
    """The follow-up tests on the real pipeline: four faces in one light, somebody's taste, and a portrait in that taste."""
    from argparse import Namespace

    from portrait_fk import studio
    from scripts import colours_afterwards, four_faces, taste_test

    args = Namespace(after=out, out=str(tmp / "four"), faces=None, prompts="configs/prompts.json", repeats=[0, 1], pairs=2)
    with pytest.raises(SystemExit, match="other faces or looks"):  # the main experiment here had one look only
        json.dump([{**look, "name": "another"} for look in json.load(open(args.prompts))], open(tmp / "other.json", "w"))
        four_faces.make(Namespace(**{**vars(args), "prompts": str(tmp / "other.json")}))
    asked = []
    compute, pipe.memo.compute = pipe.memo.compute, lambda *a, **k: asked.append(1) or compute(*a, **k)
    four_faces.make(args)
    pipe.memo.compute = compute
    with open(tmp / "four" / "images.csv", newline="") as f:
        shared = {r["run_id"] for r in csv.DictReader(f) if int(r["swaps"]) > 0}
    # a run that shares its light repeats only the 3 of 10 steps after that; one without a better light repeats nothing
    assert len(asked) == 4 * 10 + 3 * len(shared) and shared
    num = four_faces.score(args)
    page = capsys.readouterr().out
    assert num["runs"] == 4 and num["pairs"] == 2 and 0 < num["extra_time"] and "Extra time" in page and "Toy" not in page
    assert os.path.exists(tmp / "four" / "four_faces.jpg")

    num = colours_afterwards.main(Namespace(after=out, four=args.out, faces=None, out=str(tmp / "colours")))
    assert num["runs"] == 4 and all(set(num["against"][other]) == {"shared", "asked", "both"} for other in ("plain", "one_light"))
    assert num["marked_again"]["overall"] == pytest.approx(0, abs=1e-6)  # the same pictures get the same marks
    assert sorted(os.listdir(tmp / "colours")) == ["COLOURS.md", "colours.jpg", "images.csv", "numbers.json"]

    taste = Namespace(portraits=args.out, after=out, out=str(tmp / "taste"), judge="small", faces=None, prompts=args.prompts, pairs=2)
    taste_test.judge_portraits(Namespace(**{**vars(taste), "judge": ["small", "clip"]}))
    taste_test.steer(taste)
    for name, margins in (("small", "0,5,0.2\n1,5,-0.1\n2,8,0.4"), ("average", "0,5,3.0\n1,5,2.0\n2,8,-9.0")):
        (tmp / "taste" / f"people_{name}.csv").write_text(f"row,person,{name}\n{margins}\n")
    num = taste_test.score(taste)
    assert set(num["portraits"]) == {"small", "clip"} and num["people"]["questions"] == 3 and set(num["people"]["gain"]) == {"small"}
    found = num["portraits"]["small"]
    assert found["runs"] == 4 and all(0 <= right <= 1 for right in found["right"].values()) and found["taste_spread"] > 0
    assert all(num["steering"][way]["warmer"]["pairs"] == 2 for way in ("choosing", "when", "one_light"))
    assert "Portraits for two users with opposite tastes" in capsys.readouterr().out
    assert len(os.listdir(tmp / "taste" / "liked")) == len(os.listdir(tmp / "taste" / "disliked")) == 2

    photo = str(tmp / "somebody.png")
    Image.new("RGB", (64, 64), (200, 100, 30)).save(photo)
    known = json.load(open(os.path.join(out, "calibration.json")))
    json.dump({**known, "taste_spread": found["taste_spread"]}, open(tmp / "known.json", "w"))
    options = [photo, "--calibration", str(tmp / "known.json"), "--out", str(tmp / "mine")]
    made = studio.main([*options, "--likes", str(tmp / "taste" / "liked"), "--dislikes", str(tmp / "taste" / "disliked")])
    trace = json.load(open(os.path.join(made, "trace.json")))
    assert set(trace["steps"][0]["candidates"][0]["components"]) == {"identity", "lighting", "quality", "taste_light", "taste_rest"}
    shares, trust = trace["meta"]["parts"]["share"], trace["steps"][0]["trust"]  # what was measured for the judge with the same eyes
    assert (shares["taste_light"], trust["taste_rest"]) == (shares["lighting"], trust["quality"])
    said = capsys.readouterr().out
    assert "Your taste in light, from 2 pairs" in said and f"choose the folder {made}" in said  # the viewer's address works only inside the project
    with pytest.raises(SystemExit):
        studio.main([*options, "--likes", str(tmp / "taste" / "liked")])


def test_laptop_experiment_is_marked_afterwards(small_world, pipe, monkeypatch):
    """Same experiment without an NVIDIA GPU: quick previews, upright pictures, and the independent judges in a second pass."""
    from portrait_fk import laptop
    from portrait_fk.eval import experiment, mark, report
    from portrait_fk.faceid import load_faceid_adapter

    tmp, faces = small_world
    previews = []

    def load():
        load_faceid_adapter(pipe)
        monkeypatch.setattr(pipe, "size", {"width": 24, "height": 32}, raising=False)
        monkeypatch.setattr(pipe, "preview", lambda x: previews.append(len(x)) or pipe.vae.decode(x / pipe.vae.config.scaling_factor)[0], raising=False)
        return pipe

    monkeypatch.setattr(laptop, "load_laptop_pipeline", load)
    monkeypatch.setattr(laptop, "wait_for_mains", lambda: None)
    out = str(tmp / "laptop")
    experiment.main(["--laptop", "--out", out, "--faces", faces, "--max-prompts", "1", "--time-steps", "10", "--methods", "official", "two_parents"])
    plan = json.load(open(os.path.join(out, "plan.json")))
    assert (plan["seeds"], plan["pool"], plan["time_steps"]) == (1, 2, 10) and previews  # laptop defaults, but an explicit choice wins
    with open(os.path.join(out, "images.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 4 * 4 and all(r["judge_identity"] == r["judge_quality"] == "" for r in rows)
    assert Image.open(os.path.join(out, "runs", rows[0]["run_id"], "final", "00.png")).size == (24, 32)

    with pytest.raises(SystemExit, match="portrait_fk.eval.mark"):
        report.main(out)
    mark.main(out)
    with open(os.path.join(out, "images.csv"), newline="") as f:
        marked = list(csv.DictReader(f))
    assert all(r[f"judge_{k}"] not in ("", "nan") for r in marked for k in ("identity", "lighting", "quality", "face_found", "similarity"))
    assert all(a[k] == b[k] for a, b in zip(rows, marked) for k in ("run_id", "slot", "method"))
    num = report.main(out)
    assert num["laptop"] and num["comparisons"]["two_parents"]["official"]["overall"]["runs"] == 2
    page = open(os.path.join(out, "RESULTS.md"), encoding="utf-8").read()
    assert "made on a laptop" in page and "examples.jpg" in page

    # What the experiment measured now steers a portrait of someone else, in the light of any picture.
    from portrait_fk import studio

    photo, sunset = str(tmp / "me.png"), str(tmp / "sunset.png")
    Image.new("RGB", (64, 64), (10, 200, 30)).save(photo)
    Image.new("RGB", (64, 48), (250, 120, 40)).save(sunset)
    made = studio.main([photo, "--laptop", "--light-from", sunset, "--calibration", os.path.join(out, "calibration.json"), "--out", str(tmp / "me")])
    trace = json.load(open(os.path.join(made, "trace.json")))
    assert Image.open(os.path.join(made, "best.png")).size == (24, 32)
    once, end = trace["steps"]  # one check at 60% of the way: all get that light, and nobody is dropped
    assert (once["sampling_idx"], once["light_from"], once["parents"]) == (6, ["given"] * 4, [0, 1, 2, 3]) and end["parents"] == [0, 1, 2, 3]
    assert once["trust"].keys() == {"identity", "lighting", "quality"}


def test_two_parent_test_makes_and_scores_children(small_world, capsys):
    from argparse import Namespace

    from scripts import two_parent_test

    tmp, faces = small_world
    args = Namespace(out=str(tmp / "family"), faces=faces, prompts="configs/prompts.json", max_faces=2, looks=[0], laptop=False,
                     on_battery=True, time_steps=10, moments=[(3, 3), (3, 6), (6, 6)], cuts=[1, 2], children=2, show=[2])
    two_parent_test.make(args)
    made = json.load(open(os.path.join(args.out, "face0_look0", "children.json")))["children"]
    assert len(made) == (2 + 3 * 2) * 2 and {c["cut"] for c in made} == {0, 1, 2}  # copies at two moments, children at three
    two_parent_test.score(args)
    page = capsys.readouterr().out
    assert "2 plain runs, 24 children" in page and "quick test" in page and "light of step 3 given at step 6" in page
    assert os.path.exists(os.path.join(args.out, "two_parents_03_06.jpg"))

    # Every face in every light. A face in its own light is the portrait itself.
    known = str(tmp / "calibration.json")
    json.dump({"weights": {"identity": 1, "lighting": 2, "quality": 3, "diversity": 0}}, open(known, "w"))
    vars(args).update(out=str(tmp / "grid"), given=None, cut=2, calibration=known)
    two_parent_test.grid(args)
    page = json.load(open(os.path.join(args.out, "face0_look0", "grid.json")))
    assert {(p["light"], p["face"]) for p in page["portraits"]} == {(i, j) for i in range(4) for j in range(4)}
    assert page["weights"] == {"identity": 1, "lighting": 2, "quality": 3} and page["finished"] == 0.6
    assert json.load(open(os.path.join(args.out, "grids.json"))) == ["face0_look0", "face1_look1"]  # for viewer/mix.html
    assert os.path.exists(os.path.join(args.out, "face0_look0", "grid.jpg"))
    pixels = lambda face, light: np.asarray(Image.open(os.path.join(args.out, "face0_look0", f"face{face}_light{light}.jpg")), dtype=int)
    assert abs(pixels(1, 0) - pixels(1, 1)).max() > 0
    assert "What the scores of 2 x 16 portraits depend on" in capsys.readouterr().out
    by_hand = [{"face": f, "light": i, "scores": {"identity": 3 * f, "lighting": i, "quality": f + i}} for f in range(4) for i in range(4)]
    assert np.allclose([two_parent_test.who_decides(by_hand, k) for k in ("identity", "lighting", "quality")], [[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0]])


def test_one_face_is_refused_before_any_work(small_world):
    from portrait_fk.eval import experiment

    tmp, faces = small_world
    os.remove(os.path.join(faces, "face1.png"))
    with pytest.raises(SystemExit, match="at least 2 faces"):
        experiment.main(["--out", str(tmp / "out"), "--faces", faces])
