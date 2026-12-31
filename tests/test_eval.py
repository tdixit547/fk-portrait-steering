"""Marks, best-of-k, and the whole experiment from plan to report in the toy world."""

import csv
import itertools
import json
import os
import shutil

import numpy as np
import pytest

from portrait_fk.eval.metrics import best_of_k, total_score


def test_total_score_ignores_diversity_and_uses_weights():
    components = {"identity": [0.5, 0.6], "quality": [0.9, 0.1], "diversity": [0.0, -9.0]}
    assert total_score(components, {"identity": 1.0, "diversity": 0.3}).argmax() == 1
    assert total_score(components, {"identity": 1.0, "quality": 0.5, "diversity": 0.3}).argmax() == 0


def test_best_of_k_equals_brute_force():
    rng = np.random.default_rng(0)
    select, value = rng.normal(size=7), rng.normal(size=7)
    for k in range(1, 8):
        draws = [list(c) for c in itertools.combinations(range(7), k)]
        assert best_of_k(select, value, k) == pytest.approx(np.mean([value[c][select[c].argmax()] for c in draws]))
    halfway = (best_of_k(select, value, 4) + best_of_k(select, value, 5)) / 2
    assert best_of_k(select, value, 4.5) == pytest.approx(halfway)
    with pytest.raises(ValueError):
        best_of_k(select, value, 8)


def test_schedule_scales_with_steps():
    from portrait_fk.generate import SteerConfig

    assert SteerConfig.for_steps(50) == SteerConfig()  # defaults are the 50-step schedule
    c = SteerConfig.for_steps(20)
    assert (c.resampling_t_start, c.resampling_t_end, c.resample_frequency) == (6, 16, 2)


def test_noise_differs_between_pairs_but_not_between_methods():
    from portrait_fk.eval.experiment import noise_seed

    seeds = {noise_seed(f, p, s) for f in ("a", "b") for p in range(3) for s in range(4)}
    assert len(seeds) == 24  # noise_seed doesn't take the method, so every method gets the same noise


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """A small but complete experiment: 3 faces x 2 prompts, 2 plain and 2 x 5 steered runs each."""
    pytest.importorskip("diffusers")
    from portrait_fk.eval import experiment

    out = str(tmp_path_factory.mktemp("toy"))
    args = ["--out", out, "--toy", "--max-faces", "3", "--max-prompts", "2", "--pool", "2", "--seeds", "2",
            "--methods", "official", "steady", "trust", "two_parents", "trust_diverse"]
    experiment.main(args)
    return out, args


def read(out):
    with open(os.path.join(out, "images.csv"), newline="") as f:
        return list(csv.DictReader(f))


def write(out, rows):
    with open(os.path.join(out, "images.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def content(rows):
    """Everything but the times."""
    return sorted(tuple(v for k, v in r.items() if "seconds" not in k) for r in rows)


def test_experiment_makes_every_planned_image(toy):
    out, _ = toy
    rows = read(out)
    assert len(rows) == 3 * 2 * (2 + 2 * 5) * 4
    assert all(r[f"judge_{k}"] and r[f"steer_{k}"] for r in rows for k in ("identity", "lighting", "quality"))
    plain = [r for r in rows if r["method"] == "plain"]
    assert all(r["resamples"] == "0" and r["families"] == "4" for r in plain)
    assert any(int(r["resamples"]) > 0 for r in rows if r["method"] == "trust")
    assert {r["method"] for r in rows if int(r["swaps"]) > 0} == {"two_parents"}  # nobody else swaps lights


def test_restart_redoes_only_what_is_missing(toy):
    """After a disconnect: one run lost half its rows, another lost its trace file."""
    from portrait_fk.eval import experiment

    out, args = toy
    before = read(out)
    half, lost = "trust/person0/p0/s0", "steady/person1/p1/s1"
    write(out, [r for r in before if not (r["run_id"] == half and int(r["slot"]) > 1)])
    os.remove(os.path.join(out, "runs", lost, "trace.json"))
    untouched = os.path.join(out, "runs", "trust", "person2", "p1", "s1", "trace.json")
    stamp = os.stat(untouched).st_mtime_ns

    experiment.main(args)
    assert content(read(out)) == content(before)  # same images as if nothing had happened
    assert os.stat(untouched).st_mtime_ns == stamp


def test_two_cards_share_the_work(toy, tmp_path):
    """With a copy of the plain runs, a second graphics card makes exactly the images that the first one would have made."""
    from portrait_fk.eval import experiment

    out, args = toy
    rows = read(out)
    shutil.copytree(os.path.join(out, "runs", "plain"), tmp_path / "runs" / "plain")
    write(tmp_path, [r for r in rows if r["method"] == "plain"])
    experiment.main(["--out", str(tmp_path)] + args[2: args.index("--methods")] + ["--methods", "official", "two_parents", "--first-seed", "1"])
    share = [r for r in rows if r["method"] == "plain" or r["method"] in ("official", "two_parents") and r["seed"] == "1"]
    assert content(read(tmp_path)) == content(share)


def test_report_ends_in_numbers(toy):
    from portrait_fk.eval import report

    out, _ = toy
    report.main(out)
    with open(os.path.join(out, "numbers.json")) as f:
        num = json.load(f)
    page = open(os.path.join(out, "RESULTS.md"), encoding="utf-8").read()
    assert "Toy rehearsal" in page and "Too small to conclude anything" in page and "INTERIM" not in page
    assert num["runs_done"] == num["runs_planned"] == 72 and num["pairs"] == 6
    main = num["comparisons"]["two_parents"]["official"]["overall"]
    assert main["low"] < main["diff"] < main["high"] and main["runs"] == 12 and 0 <= main["win_rate"] <= 1
    assert main["faces_won"] <= main["faces"] == 3 and f"**{main['faces_won']} of 3** people" in page
    assert ".0 plain" not in page and "1** plain images" not in page
    assert "make 4 plain images and keep the best one" in page  # the simplest alternative stands next to the main result
    # nearly 1: the sampler leaves a trace of noise after the last preview
    assert num["trust_curves"]["49"] == pytest.approx({"identity": 1.0, "lighting": 1.0, "quality": 1.0}, abs=0.02)
    assert num["delivered"]["one plain image"]["overall"] == pytest.approx(0, abs=1e-9)  # that is the zero of the scale
    # the page adds up: what the three steps add is the whole difference
    steps = [num["comparisons"][new][old]["overall"]["diff"] for old, new, _ in report.LADDER]
    assert sum(steps) == pytest.approx(main["diff"]) and "What each step adds" in page
    # first portraits die out one after the other; the count from the family trees agrees with the one kept during the runs
    assert "When does steering settle on one face?" in page
    for m, steps in num["faces_left"].items():
        faces = [v["faces"] for v in steps.values()]
        assert 4 >= faces[0] and faces == sorted(faces, reverse=True) and faces[-1] == pytest.approx(num["delivered"][m]["families"])
        assert all((v["settled"] == 1) == (v["faces"] == 1) for v in steps.values())
    steady = [v["in_race"] for v in num["faces_left"]["steady"].values()][:-1]  # every check before the end is equally strict
    assert max(steady) - min(steady) < 0.3 and all(1.4 < v < 2 for v in steady) and "How strict is a check?" in page
    assert 0.5 < num["agreement"]["identity"] <= 1 and "the judges that steer and those that mark agree" in page
    assert all(0 < v < 1.5 for left in num["variety_left"].values() for v in left.values()) and "keep this much of the differences" in page
    look = num["part_curves"]["2"]["share"]
    assert look["lighting"] > 0.9 and look["identity"] < 0.3 and set(num["cut"].values()) <= {2, 4}
    for name in ("best_of_k.png", "trust_curves.png", "part_curves.png", "who_decides.png", "examples.jpg", "families.jpg"):
        assert os.path.getsize(os.path.join(out, name)) > 10_000


@pytest.mark.parametrize("model", ["laptop", "gpu"])
def test_measured_settings_fit_the_portrait_tool(model):
    """configs/calibration_*.json are what studio.py steers with when no other file is given."""
    from portrait_fk.parts import PartTable
    from portrait_fk.trust import TrustTable

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "configs", f"calibration_{model}.json")) as f:
        known = json.load(f)
    trust, parts = TrustTable.from_dict(known["trust"]), PartTable(**known["parts"])
    assert set(known["weights"]) == {"identity", "lighting", "quality"} and max(trust.steps) < known["time_steps"]
    believed = {k: np.diff(v)[0] for k, v in trust.predict(min(trust.steps), {"identity": [0.0, 1.0], "lighting": [0.0, 1.0]}).items()}
    assert 0 <= believed["identity"] < believed["lighting"] < 1.2  # at the first check, light counts for more than likeness
    assert parts.share["lighting"] > 0.6 and parts.share["identity"] < 0.1
    assert known["quality"] == {"laptop": "Aesthetic", "gpu": "PickScore"}[model]


def test_four_faces_share_one_light(toy, tmp_path):
    """The same four portraits twice: as they are, and with the best light of the four. Nobody is dropped."""
    from argparse import Namespace

    from scripts import four_faces

    args = Namespace(after=toy[0], out=str(tmp_path), faces=None, prompts=None, repeats=[0, 1], pairs=None)
    four_faces.make(args)
    rows = read(tmp_path)
    assert len(rows) == 6 * 2 * 2 * 4 and all(r["families"] == "4" for r in rows)
    write(tmp_path, rows[:-3])  # as if the last run had been cut off
    four_faces.make(args)
    assert content(read(tmp_path)) == content(rows)

    images = {(r["method"], r["face"], r["prompt_idx"], r["seed"], int(r["slot"])): r for r in rows}
    untouched = 0
    for method, *run in {key[:4] for key in images}:
        if method == "one_light":
            with open(os.path.join(tmp_path, "runs", images[(method, *run, 0)]["run_id"], "trace.json")) as f:
                steps = json.load(f)["steps"]
            assert [s["sampling_idx"] for s in steps] == [30, 49] and all(s["parents"] == [0, 1, 2, 3] for s in steps)
            for slot, giver in enumerate(steps[0]["light_from"]):
                before, after = images[("plain", *run, slot)], images[(method, *run, slot)]
                same = all(before[k] == after[k] for k in before if k.startswith(("steer_i", "steer_l", "steer_q", "judge_i", "judge_l", "judge_q")))
                assert same == (giver is None)  # whoever gets no light stays exactly the picture it was
                untouched += same
    assert untouched >= 12  # at least the owner of the best light, in every run

    num = four_faces.score(args)
    assert num["runs"] == 12 and num["pairs"] == 6 and num["repeats"] == 2
    assert num["light"]["arrives"] > 0.9 and num["light"]["got_light"] == 48 - untouched and num["gain"]["lighting"]["diff"] > 0
    assert set(num["against"]) == {"official", "steady", "trust", "two_parents", "trust_diverse"}
    page = open(tmp_path / "FOUR_FACES.md", encoding="utf-8").read()
    assert "Toy rehearsal" in page and "the best of the same 4 portraits" in page and "Extra time" not in page
    assert os.path.getsize(tmp_path / "four_faces.jpg") > 10_000

    write(tmp_path, [r for r in rows if r["face"] == "person0"])  # an unfinished test can be scored too
    assert four_faces.score(args)["pairs"] == 2


def test_a_very_fast_computer_is_no_problem(toy, tmp_path):
    """Toy runs can be so quick that their time is rounded to 0.00 seconds."""
    from portrait_fk.eval import report

    shutil.copytree(toy[0], tmp_path / "fast")
    rows = read(tmp_path / "fast")
    write(tmp_path / "fast", [{**r, "wall_seconds": 0.0, "check_seconds": 0.0} for r in rows])
    num = report.main(str(tmp_path / "fast"))
    assert all(num["delivered"][m]["extra_time"] == 0 for m in ("official", "two_parents"))


def test_the_next_idea_is_calculated_from_the_published_marks():
    import subprocess
    import sys

    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "next_idea.py")
    said = subprocess.run([sys.executable, script], capture_output=True, text=True, check=True).stdout
    assert "+0.07 standard deviations" in said and "not a result" in said  # the README quotes this number


def test_report_marks_unfinished_results(toy, tmp_path):
    from portrait_fk.eval import report

    out = str(tmp_path / "interim")
    shutil.copytree(toy[0], out)
    rows = [r for r in read(out) if r["method"] == "plain" or r["seed"] == "0"]
    with open(os.path.join(out, "images.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report.main(out)
    assert "INTERIM:** 42 of 72" in open(os.path.join(out, "RESULTS.md"), encoding="utf-8").read()


def test_comparison_recovers_a_known_effect(toy):
    """Add exactly 0.5 SD to every trust image and check that the report finds 0.5 more."""
    from portrait_fk.eval.report import Results

    r = Results(toy[0])
    before = r.versus("trust", "official", "overall")
    r.delivered.loc[r.delivered["method"] == "trust", "overall"] += 0.5
    after = r.versus("trust", "official", "overall")
    assert after["diff"] - before["diff"] == pytest.approx(0.5)
    assert after["high"] - after["low"] == pytest.approx(before["high"] - before["low"])
