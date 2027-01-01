"""
Turn an experiment folder into numbers: RESULTS.md, numbers.json, four charts and two picture sheets.

    python -m portrait_fk.eval.report runs/main

Works on unfinished experiments too (the page is then marked INTERIM). The main comparison is
fixed in advance: our full method (two parents) vs official steering, on the overall mark. The
methods in between add one thing at a time, so they show what each idea is worth on its own.

Units: a mark of +1.0 means "one standard deviation better than a typical plain image of the
same face and prompt". Intervals are 95% t-intervals over face-prompt pairs, seeds averaged first.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from portrait_fk.eval.experiment import IMPORTANCE, Calibration, calibrate, example_pairs, run_id
from portrait_fk.eval.metrics import best_of_k, total_score
from portrait_fk.parts import SWAP_FROM, fit_parts
from portrait_fk.tracing import final_components, load_trace
from portrait_fk.trust import balanced_weights, fit_trust, step_components, within_run_corr

NAMES = {"identity": "Likeness", "lighting": "Lighting", "quality": "Quality", "overall": "Overall"}
METHOD_NAMES = {
    "official": "Official steering", "steady": "Steady steering", "trust": "When (ours)",
    "two_parents": "When + where (ours)", "trust_diverse": "When + diversity penalty",
}
# What each method adds to the one before it.
LADDER = [
    ("official", "steady", "The same selection pressure at every check (a known technique)"),
    ("steady", "trust", "**When:** a judge counts only once it can see"),
    ("trust", "two_parents", "**Where:** every face is judged in the best light on offer, so a child can have two parents"),
]
PAIR = ["face", "prompt_idx"]
COLOURS = {"identity": "#257de0", "lighting": "#f47230", "quality": "#00b894"}


class Results:
    """Everything the report needs, computed from one experiment folder."""

    def __init__(self, out: str):
        self.out = out
        with open(os.path.join(out, "plan.json")) as f:
            self.plan = json.load(f)
        df = pd.read_csv(os.path.join(out, "images.csv"))
        if df["judge_lighting"].isna().any():
            raise SystemExit(f"Not all images have been marked by the independent judges yet. First run: python -m portrait_fk.eval.mark {out}")
        self.marks = [k for k in IMPORTANCE if df[f"judge_{k}"].notna().any()]
        self.pool_size = self.plan["pool"] * self.plan["particles"]
        self.runs_done, self.runs_planned = df["run_id"].nunique(), self.plan["runs"]

        plain = df[df["method"] == "plain"]
        self.traces: Dict[str, List[dict]] = {
            face: [load_trace(os.path.join(out, "runs", r, "trace.json")) for r in sub["run_id"].unique()]
            for face, sub in plain.groupby("face")
        }
        if len(self.traces) < 2 or (plain.groupby(PAIR).size() < self.pool_size).any():
            raise SystemExit("The plain runs aren't finished yet; there is nothing to compare with.")
        self.calibration = calibrate(self.traces)
        self.weights = {face: known.weights(IMPORTANCE) for face, known in self.calibration.items()}

        groups = plain.groupby(PAIR)
        self.typical = {k: (groups[f"judge_{k}"].mean().rename("centre"), np.sqrt(groups[f"judge_{k}"].var().mean())) for k in self.marks}
        df = self.rated(df)
        self.pool = df[df["method"] == "plain"]
        steered = df[df["method"] != "plain"]
        self.steered = steered
        self.delivered = delivered(steered)
        self.methods = [m for m in METHOD_NAMES if m in set(self.delivered["method"])]

    def rated(self, images: pd.DataFrame) -> pd.DataFrame:
        """
        Adds to each image its steering score ("select"), which decides what is delivered, and its marks, which say how good
        it is: in units of the spread between this experiment's plain images of the same face and prompt.
        """
        images = images.assign(select=0.0)
        for face, w in self.weights.items():
            rows = images["face"] == face
            images.loc[rows, "select"] = total_score({k: images.loc[rows, f"steer_{k}"] for k in IMPORTANCE}, w)
        for k, (centre, spread) in self.typical.items():
            images[k] = (images[f"judge_{k}"] - images.join(centre, on=PAIR)["centre"]) / spread
        images["overall"] = sum(IMPORTANCE[k] * images[k] for k in self.marks) / sum(IMPORTANCE[k] for k in self.marks)
        return images

    # ---- comparisons -------------------------------------------------------------------------
    def plain_best_of(self, k: float, column: str) -> pd.Series:
        """Expected value for each face-prompt pair when the best of k plain images is delivered."""
        return pd.Series({p: best_of_k(g["select"], g[column], k) for p, g in self.pool.groupby(PAIR)}).rename_axis(PAIR)

    def of(self, method: str, column: str) -> pd.Series:
        return self.delivered[self.delivered["method"] == method].groupby(PAIR)[column].mean()

    def versus(self, method: str, other: str, column: str) -> dict:
        """`other` is another method (matched on face, prompt and seed) or 'best_of_<k>'."""
        if other.startswith("best_of_"):
            diff = (self.of(method, column) - self.plain_best_of(float(other[8:]), column)).dropna()
            return {**interval(diff), "win_rate": float((diff > 0).mean())}
        return matched(self.delivered, method, other, column)

    def plain_equivalent(self, method: str) -> Optional[float]:
        """How many plain images you'd have to make and pick from to match this method. None = more than the pool."""
        target = self.of(method, "overall")
        ks = range(1, self.pool_size + 1)
        curve = [self.plain_best_of(k, "overall").reindex(target.index).mean() for k in ks]
        above = [k for k, v in zip(ks, curve) if v >= target.mean()]
        if not above:
            return None
        k = above[0]
        return 1.0 if k == 1 else k - 1 + (target.mean() - curve[k - 2]) / (curve[k - 1] - curve[k - 2])

    # ---- when can each judge see? ------------------------------------------------------------
    def trust_curves(self) -> Dict[int, Dict[str, float]]:
        table = fit_trust([t for ts in self.traces.values() for t in ts])
        return {step: {k: fits[k]["corr"] for k in IMPORTANCE} for step, fits in table.steps.items()}

    # ---- where does each judge look? ---------------------------------------------------------
    def part_curves(self) -> Dict[int, dict]:
        """Per cut-off: the share of each judge's score that travels with the light, and what mixing costs and could gain."""
        traces = [t for ts in self.traces.values() for t in ts]
        weights = balanced_weights(traces, IMPORTANCE)
        runs = [{k: v for k, v in final_components(t).items() if k in IMPORTANCE} for t in traces]
        return {
            cut: {"share": table.share, "cost": table.total_cost(weights), "gain": table.advantage(runs, weights)}
            for cut, table in sorted(fit_parts(traces).items())
        }

    def early_ranking(self) -> Dict[int, Dict[str, float]]:
        """
        How well does the combined early score rank the finished images, taken at face value and
        translated by trust? The trust used for a face never saw that face.
        """
        out = {}
        for step in self.trust_curves():
            raw, translated, final = [], [], []
            for face, traces in self.traces.items():
                table, w = self.calibration[face].trust, self.weights[face]
                for t in traces:
                    early = {k: v for k, v in step_components(t, step).items() if k in IMPORTANCE}
                    raw.append(total_score(early, w))
                    translated.append(total_score(table.predict(step, early), w))
                    final.append(total_score(final_components(t), w))
            out[step] = {"face_value": within_run_corr(raw, final), "trust": within_run_corr(translated, final)}
        return out

    # ---- when does steering settle on one face? ----------------------------------------------
    def faces_left(self, method: str) -> Dict[int, dict]:
        """
        After each check: how many of the first portraits still have descendants, in what share of the runs it is only one,
        and how many portraits the weighing left in the race (the effective sample size; all of them = nobody was favoured).
        """
        left, race = {}, {}
        for run in self.steered[self.steered["method"] == method]["run_id"].unique():
            trace = os.path.join(self.out, "runs", run, "trace.json")
            family = list(range(self.plan["particles"]))
            for step in load_trace(trace)["steps"] if os.path.exists(trace) else []:
                family = [family[parent] for parent in step["parents"]]
                left.setdefault(step["sampling_idx"], []).append(len(set(family)))
                race.setdefault(step["sampling_idx"], []).append(step["ess"])
        return {step: {"faces": float(np.mean(n)), "settled": float(np.mean(np.array(n) == 1)), "in_race": float(np.mean(race[step])), "runs": len(n)}
                for step, n in sorted(left.items())}

    def variety_left(self, method: str) -> Dict[str, float]:
        """How much the finished portraits of one run still differ in each mark, compared with those of a plain run."""
        marks = [f"judge_{k}" for k in self.marks]
        spread = lambda rows: rows.groupby("run_id")[marks].std().mean()
        return {k[6:]: float(v) for k, v in (spread(self.steered[self.steered["method"] == method]) / spread(self.pool)).items()}

    def agreement(self) -> Dict[str, float]:
        """How far the judge that steers and the one that marks agree about the plain portraits of one run (correlation)."""
        runs = [g for _, g in self.pool.groupby("run_id")]
        return {k: within_run_corr([g[f"steer_{k}"].to_numpy() for g in runs], [g[f"judge_{k}"].to_numpy() for g in runs]) for k in self.marks}

    def cost(self, method: str) -> dict:
        runs = self.steered[self.steered["method"] == method].drop_duplicates("run_id")
        checking, total = runs["check_seconds"].mean(), runs["wall_seconds"].mean()
        # a toy run can be so quick that both are 0.00 seconds
        return {"seconds_per_portrait": float(total), "extra_time": float(checking / (total - checking)) if total > checking else 0.0}


def delivered(images: pd.DataFrame) -> pd.DataFrame:
    """The image of each run that the steering judges like best."""
    return images.loc[images.groupby("run_id")["select"].idxmax()]


def matched(best: pd.DataFrame, method: str, other: str, column: str) -> dict:
    """The difference between the delivered images of two methods, run by run from the same noise."""
    wide = best.pivot(index=PAIR + ["seed"], columns="method", values=column)
    diff = (wide[method] - wide[other]).dropna()
    by_face = diff.groupby(level="face").mean()
    # Identical outcomes (nothing was resampled differently) count as half a win.
    return {**interval(diff.groupby(level=PAIR).mean()), "win_rate": float(((diff > 0) + 0.5 * (diff == 0)).mean()), "runs": len(diff),
            "faces_won": int((by_face > 0).sum()), "faces": len(by_face)}


def interval(diff: pd.Series) -> dict:
    from scipy import stats

    n, mean = len(diff), float(diff.mean())
    half = float(stats.t.ppf(0.975, n - 1) * diff.sem()) if n > 1 else float("nan")
    return {"diff": mean, "low": mean - half, "high": mean + half, "pairs": n}


def verdict(c: dict) -> str:
    return "better" if c["low"] > 0 else "worse" if c["high"] < 0 else "no clear difference"


def compute(r: Results) -> dict:
    """All numbers, as one JSON-ready dict."""
    n = r.plan["particles"]
    columns = r.marks + ["overall"]
    numbers = {
        "toy": r.plan["toy"], "laptop": r.plan["laptop"], "runs_done": r.runs_done, "runs_planned": r.runs_planned,
        "pairs": len(r.plan["faces"]) * len(r.plan["prompts"]), "particles": n,
        "faces_left": {m: r.faces_left(m) for m in r.methods}, "variety_left": {m: r.variety_left(m) for m in r.methods},
        "agreement": r.agreement(), "trust_curves": r.trust_curves(), "early_ranking": r.early_ranking(), "part_curves": r.part_curves(),
        "delivered": {}, "comparisons": {}, "plain_curve": {
            k: float(r.plain_best_of(k, "overall").mean()) for k in range(1, r.pool_size + 1)
        },
    }
    raw = {k: f"judge_{k}" for k in r.marks}
    delivered = {"one plain image": lambda c: r.plain_best_of(1, c), f"best of {n} plain images": lambda c: r.plain_best_of(n, c)}
    delivered.update({m: lambda c, m=m: r.of(m, c) for m in r.methods})
    for name, get in delivered.items():
        numbers["delivered"][name] = {"overall": float(get("overall").mean()), **{k: float(get(c).mean()) for k, c in raw.items()}}
    for m in r.methods:
        runs = r.delivered[r.delivered["method"] == m]
        all_runs = r.steered[r.steered["method"] == m].drop_duplicates("run_id")
        numbers["delivered"][m].update(
            plain_equivalent=r.plain_equivalent(m), families=float(all_runs["families"].mean()), swaps=float(all_runs["swaps"].mean()),
            no_face=float(1 - runs["judge_face_found"].mean()), **r.cost(m),
        )
        # Fair on time as well as on image count: checking previews costs extra seconds.
        same_time = n * (1 + numbers["delivered"][m]["extra_time"])
        timed = [] if r.plan["toy"] or same_time > r.pool_size else [f"best_of_{same_time:.2f}"]
        others = [f"best_of_{n}"] + timed + r.methods[: r.methods.index(m)]
        numbers["comparisons"][m] = {o: {c: r.versus(m, o, c) for c in columns} for o in others}
    if "two_parents" in r.methods:
        numbers["cut"] = {face: known.parts(IMPORTANCE).cut for face, known in r.calibration.items()}
    pool_faces = r.pool["judge_face_found"]
    numbers["no_face_plain"] = float(1 - pool_faces.mean())
    return numbers


# ---- writing it up -----------------------------------------------------------------------------
def fmt(c: dict) -> str:
    return f"{c['diff'] + 0.0:+.2f} ({c['low']:+.2f} to {c['high']:+.2f})"


def usual_cut(num: dict) -> int:
    """The cut-off between light and rest that was used for most faces."""
    cuts = list(num["cut"].values())
    return max(set(cuts), key=cuts.count)


def write_markdown(r: Results, num: dict) -> str:
    n, L = num["particles"], []
    add = L.append
    add("# Results")
    if num["toy"]:
        add("\n> **Toy rehearsal.** Cartoon portraits from an exact mini-model, made on a laptop. These numbers show that the "
            "method and this report work. They are not results about real portraits.")
    if num["laptop"]:
        add(f"\n> **Real portraits, made on a laptop.** The image model is a smaller, distilled Stable Diffusion 1.5 (BK-SDM-Tiny) with "
            f"{r.plan['time_steps']} steps, and a small aesthetic model steers quality in place of PickScore. Likeness and quality are marked by "
            "the same independent judges as on a GPU.")
    if num["runs_done"] < num["runs_planned"]:
        add(f"\n> **INTERIM:** {num['runs_done']} of {num['runs_planned']} planned runs are finished. Don't quote these as final.")
    if num["pairs"] < 10:
        add(f"\n> **Too small to conclude anything:** only {num['pairs']} face-prompt pairs. This checks that everything runs.")

    compared = num["comparisons"]
    add("\n## The main result\n")
    if "official" in compared.get("two_parents", {}):
        c = compared["two_parents"]["official"]["overall"]
        add(f"Our steering (when + where) vs the official recipe, overall mark: **{fmt(c)}** standard deviations, i.e. **{verdict(c)}**. "
            f"Its portrait was better in **{c['win_rate']:.0%}** of {c['runs']} matched runs, and on average for **{c['faces_won']} of {c['faces']}** people.")
    else:
        add("The main comparison (when + where vs official) has no finished runs yet.")
    baseline = compared.get("two_parents", {}).get(f"best_of_{n}")
    if baseline:
        c = baseline["overall"]
        add(f"\nThe simplest alternative is to make {n} plain images and keep the best one. Against that, our steering scores **{fmt(c)}**, i.e. **{verdict(c)}**.")
    steps = [(text, compared[new][old]["overall"]) for old, new, text in LADDER if old in compared.get(new, {})]
    if steps:
        add("\nWhat each step adds, on top of the row above it:\n\n| Added | Overall mark (SD) | Matched runs won | Verdict |\n|---|---|---|---|")
        for text, c in steps:
            add(f"| {text} | **{fmt(c)}** | {c['win_rate']:.0%} | {verdict(c)} |")

    add("\n## Headline numbers\n\n| What | Number |\n|---|---|")
    for m in r.methods:
        eq = num["delivered"][m]["plain_equivalent"]
        size = f"more than {r.pool_size}" if eq is None else f"about {eq:.0f}"
        add(f"| {METHOD_NAMES[m]} with {n} images is as good as picking the best of | **{size}** plain image{'' if size == 'about 1' else 's'} |")
    for k in IMPORTANCE:
        # the last check looks at the finished picture, so it says nothing about seeing early
        checks = list(num["trust_curves"].items())[:-1]
        seen = next((f"step **{s}** of {r.plan['time_steps']}" for i, (s, _) in enumerate(checks) if all(v[k] >= 0.5 for _, v in checks[i:])), "**no** check")
        add(f"| The {NAMES[k].lower()} judge can be relied on (correlation 0.5 or more) from | {seen} |")
    if "cut" in num:
        cut = usual_cut(num)
        for k in IMPORTANCE:
            add(f"| Share of the {NAMES[k].lower()} score that comes with the light | **{num['part_curves'][cut]['share'][k]:.0%}** |")
        add(f"| Lights swapped per run of {n} images (when + where) | **{num['delivered']['two_parents']['swaps']:.1f}** |")
    if not num["toy"]:
        for m in r.methods:
            add(f"| {METHOD_NAMES[m]}: time per run of {n} images | {num['delivered'][m]['seconds_per_portrait']:.0f} s "
                f"({num['delivered'][m]['extra_time']:.0%} more than plain) |")

    add("\n## The delivered portrait\n\nLikeness and quality are marked by models that take no part in steering. Lighting is a direct "
        "measurement of the pixels (0 = on target), by the same meter that steers: there is no judge to fool, but no second opinion either.\n\n"
        "Among the plain portraits of one run, the judges that steer and those that mark agree at "
        + " and ".join(f"{num['agreement'][k]:.2f} for {NAMES[k].lower()}" for k in r.marks if k != "lighting") + " (correlation, 1 = perfectly).\n")
    add("| Method | " + " | ".join(NAMES[k] for k in r.marks) + " | Overall (SD) | Families left | No face found |")
    add("|---|" + "---|" * (len(r.marks) + 3))
    for name, v in num["delivered"].items():
        families = f"{v['families']:.1f} of {n}" if "families" in v else ""
        no_face = f"{v.get('no_face', num['no_face_plain'] if name == 'one plain image' else float('nan')):.0%}"
        add(f"| {METHOD_NAMES.get(name, name)} | " + " | ".join(f"{v[k]:.3f}" for k in r.marks)
            + f" | {round(v['overall'], 2) + 0.0:+.2f} | {families} | {'' if 'nan' in no_face else no_face} |")
    add("\n![best of k](best_of_k.png)")
    if num["examples"]:
        add("\n![examples](examples.jpg)\n\nNot hand-picked: always the first seed, and one prompt per face in a fixed order.")
    if num["families"]:
        add("\n### Portraits with two parents\n\n![families](families.jpg)\n\nThe same runs. For each delivered portrait: the moment it "
            "gained the most light from another portrait, both parents as the judges saw them, and what the child grew into.")

    add("\n## Differences with 95% intervals\n\nIn standard deviations. An interval that includes 0 means no clear difference.\n")
    add("| Comparison | " + " | ".join(NAMES[k] for k in r.marks + ["overall"]) + " | Wins | Verdict |")
    add("|---|" + "---|" * (len(r.marks) + 3))
    for m, others in num["comparisons"].items():
        for other, cols in others.items():
            if other.startswith("best_of_"):
                k = float(other[8:])
                label = f"best of {k:.0f} plain" if k == n else f"best of {k:.2g} plain (same time)"
            else:
                label = METHOD_NAMES[other].lower()
            add(f"| {METHOD_NAMES[m]} vs {label} | " + " | ".join(fmt(cols[c]) for c in r.marks + ["overall"])
                + f" | {cols['overall']['win_rate']:.0%} | {verdict(cols['overall'])} |")

    if "cut" in num:
        add("\n## Who decides what, and when?\n\n![who decides what](who_decides.png)\n\nMeasured on the plain images. A judge's say is its importance, "
            "times how well its early score predicts its final one, times the share of its score that depends on this part of the picture. In the "
            "official recipe, every judge has its full say about the whole picture from the first check.")

    add("\n## When can each judge see?\n\nCorrelation between a judge's score on the preview and its score on the finished image, "
        "among images of the same run. 1 = the early score already ranks the images correctly.\n")
    add("![trust curves](trust_curves.png)\n")
    add("| Step | " + " | ".join(NAMES[k] for k in IMPORTANCE) + " | All, at face value | All, with trust |")
    add("|---|" + "---|" * (len(IMPORTANCE) + 2))
    for s, v in num["trust_curves"].items():
        e = num["early_ranking"][s]
        add(f"| {s} | " + " | ".join(f"{v[k]:.2f}" for k in IMPORTANCE) + f" | {e['face_value']:.2f} | {e['trust']:.2f} |")

    settling = {m: steps for m, steps in num["faces_left"].items() if steps}
    if settling:
        add(f"\n## When does steering settle on one face?\n\nEvery run starts with {n} different portraits, and every check may replace weak ones by "
            "copies of strong ones. The average number of first portraits that still have descendants after each check, and in brackets the "
            "share of the runs that have only one left. From then on, all that is left to choose from are variations of the same portrait.\n")
        add("| Step | " + " | ".join(METHOD_NAMES[m] for m in settling) + " |\n|---|" + "---|" * len(settling))
        for step in sorted({step for steps in settling.values() for step in steps}):
            cells = [f"{steps[step]['faces']:.1f} ({steps[step]['settled']:.0%})" if step in steps else "" for steps in settling.values()]
            add(f"| {step} | " + " | ".join(cells) + " |")
        checks = sorted(set.intersection(*(set(steps) for steps in settling.values())))
        add(f"\nHow strict is a check? It weighs the {n} portraits before it copies them, and this many are left in the race on average "
            f"({n} = all count the same, 1 = one takes it all):\n\n| | " + " | ".join(METHOD_NAMES[m] for m in settling) + " |\n|---|" + "---|" * len(settling))
        for name, step in (("first check", checks[0]), ("last check before the end", checks[-2])):
            add(f"| {name}, step {step} | " + " | ".join(f"{steps[step]['in_race']:.1f}" for steps in settling.values()) + " |")
        add(f"\nThe {n} finished portraits of a steered run keep this much of the differences that {n} plain portraits have. The less is left, "
            "the less the final choice can still gain.\n\n| | " + " | ".join(METHOD_NAMES[m] for m in settling) + " |\n|---|" + "---|" * len(settling))
        for k in r.marks:
            add(f"| {NAMES[k]} | " + " | ".join(f"{num['variety_left'][m][k]:.0%}" for m in settling) + " |")

    if num["part_curves"]:
        add("\n## Where does each judge look?\n\nMeasured by swapping the light between finished plain images: does a judge's score follow the "
            "light (1) or stay with the rest of the picture (0)? The cut-off says how much of the picture counts as light: the n x n coarsest "
            "spatial frequencies. Cost is what mixing itself does to the overall steering score. Gain is how much better the best child of any "
            "two parents should be than the best single image, in standard deviations.\n")
        add("![where each judge looks](part_curves.png)\n")
        add("| Cut-off | " + " | ".join(NAMES[k] for k in IMPORTANCE) + " | Cost of mixing | Expected gain |")
        add("|---|" + "---|" * (len(IMPORTANCE) + 2))
        for cut, v in num["part_curves"].items():
            used = " (used)" if cut in num.get("cut", {}).values() else ""
            add(f"| {cut}{used} | " + " | ".join(f"{v['share'][k]:.2f}" for k in IMPORTANCE) + f" | {v['cost'] + 0.0:+.2f} | {v['gain'] + 0.0:+.2f} |")

    add(f"\n## How to read this\n\n- {num['pairs']} face-prompt pairs. Pairs that share a face aren't fully independent, so the intervals are a little too narrow.\n"
        "- Overall counts likeness twice as much as lighting and quality, the same as during steering.\n"
        "- When + where vs official was chosen as the main comparison in advance. Treat the other rows as supporting evidence.\n"
        "- Families left: how many of the first candidates still have descendants. 1 means the final images are variations of one portrait.")
    return "\n".join(L) + "\n"


INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def chart_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                         "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def who_decides_chart(path: str, when: Dict[int, Dict[str, float]], share: Dict[str, float], time_steps: int, note: str = "") -> None:
    """A judge's say over time, about the light and about everything else. `when`: its trust per step, `share`: how much it looks at the light."""
    plt, steps = chart_style(), list(when)
    finished = [100 * s / time_steps for s in steps[:-1]] + [100]  # the last check looks at the finished picture
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True)
    for ax, title, part in zip(axes, ("Who decides about the light?", "Who decides about everything else?"), (share, {k: 1 - v for k, v in share.items()})):
        say = [[IMPORTANCE[k] * max(0.0, when[s][k]) * part[k] for s in steps] for k in COLOURS]
        ax.stackplot(finished, say, colors=list(COLOURS.values()), labels=[f"{NAMES[k]} judge" for k in COLOURS], edgecolor="white", linewidth=1.5)
        ax.set(xlim=(finished[0], 100), xlabel="how much of the picture is finished")
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].axvline(100 * SWAP_FROM, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    axes[0].annotate("the best light\nis handed over", (100 * SWAP_FROM, axes[0].get_ylim()[1]), (6, -4), textcoords="offset points", va="top", fontsize=9, color=INK)
    axes[0].set_ylabel("say in the decision")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9, reverse=True)
    if note:
        fig.text(0.99, 0.01, note, ha="right", fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def charts(r: Results, num: dict) -> None:
    plt = chart_style()
    note = "Toy rehearsal, not real portraits" if num["toy"] else ""

    def finish(fig, ax, title, name):
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        if note:
            fig.text(0.99, 0.01, note, ha="right", fontsize=8, color=SOFT)
        fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
        fig.savefig(os.path.join(r.out, name), dpi=160, facecolor="white")
        plt.close(fig)

    def judge_lines(xs, value, title, name, **labels):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for k, colour in COLOURS.items():
            ax.plot(range(len(xs)), [value(x, k) for x in xs], color=colour, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=NAMES[k])
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set(ylim=(min(0, ax.get_ylim()[0]), 1.04), **labels)
        ax.legend(frameon=False, loc="lower right")
        finish(fig, ax, title, name)

    judge_lines(list(num["trust_curves"]), lambda step, k: num["trust_curves"][step][k], "When can each judge see?", "trust_curves.png",
                xlabel=f"denoising step (of {r.plan['time_steps']})", ylabel="correlation with final score")
    if num["part_curves"]:
        judge_lines(list(num["part_curves"]), lambda cut, k: num["part_curves"][cut]["share"][k], "Where does each judge look?", "part_curves.png",
                    xlabel="how much of the picture is swapped (coarsest n x n frequencies)", ylabel="share of the score that follows")

    if "cut" in num:
        who_decides_chart(os.path.join(r.out, "who_decides.png"), num["trust_curves"], num["part_curves"][usual_cut(num)]["share"], r.plan["time_steps"], note)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ks = list(num["plain_curve"])
    ax.plot(ks, list(num["plain_curve"].values()), color="#9a9a9a", linewidth=2, label="Best of k plain images")
    marks, too_close = [num["delivered"][m]["overall"] for m in r.methods], 0.04 * np.ptp([*num["plain_curve"].values()])
    for i, (m, y, colour) in enumerate(zip(r.methods, marks, ("#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd0"))):
        beside = sum(abs(y - other) < too_close for other in marks[:i])  # side by side, so that no dot hides another
        ax.plot([num["particles"] * 2 ** (0.12 * beside)], [y], "o", color=colour, markersize=10, markeredgecolor="white", markeredgewidth=2, label=f"{METHOD_NAMES[m]}: {y:+.2f}")
    ax.set_xscale("log", base=2)
    ticks = [k for k in (1, 2, 4, 8, 16, 32) if k <= r.pool_size]
    ax.set_xticks(ticks, [str(k) for k in ticks])
    ax.set(xlabel="images generated", ylabel="overall mark (SD)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    finish(fig, ax, f"What {num['particles']} steered images are worth", "best_of_k.png")


def picture_grid(path: str, grid: List[List[str]], columns: List[str], rows: Optional[List[str]] = None, framed=()) -> None:
    """Save the pictures in these files as one sheet, all in the shape of the last one. `framed` cells (row, column) stand out."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    pictures = [[Image.open(file).convert("RGB") for file in row] for row in grid]
    width, height = pictures[-1][-1].size
    size = (256, round(256 * height / width))
    fig, axes = plt.subplots(len(grid), len(grid[0]), figsize=(1.7 * len(grid[0]) + 0.2, 1.7 * len(grid) * height / width + 0.4), squeeze=False)
    for ax, picture in zip(axes.flat, (p for row in pictures for p in row)):
        ax.imshow(ImageOps.fit(picture, size))
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(False)
    for cell in framed:
        axes[cell].spines[:].set(visible=True, color="#f47230", linewidth=3)
    for ax, name in zip(axes[0], columns):
        ax.set_title(name, fontsize=9, color="#191919")
    for ax, name in zip(axes[:, 0], rows or []):
        ax.set_ylabel(name, fontsize=9, color="#191919")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=130, facecolor="white", pil_kwargs={"quality": 88})
    plt.close(fig)


def example_sheet(r: Results) -> bool:
    """The delivered portraits side by side, for the fixed example pairs."""
    def delivered(rows, run):
        rows = rows[rows["run_id"] == run]
        return "" if rows.empty else os.path.join(r.out, "runs", run, "final", f"{int(rows.loc[rows['select'].idxmax(), 'slot']):02d}.png")

    names = ["target" if r.plan["toy"] else "reference face", f"best of {r.plan['particles']} plain"] + [METHOD_NAMES[m] for m in r.methods]
    looks, sheet = [], []
    for face, p in example_pairs(r.plan["faces"], r.plan["prompts"]):
        paths = [os.path.join(r.out, "targets", f"{face}.png"), delivered(r.pool, run_id("plain", face, p, 1000))]
        paths += [delivered(r.steered, run_id(m, face, p, 0)) for m in r.methods]
        if all(os.path.exists(path) for path in paths):  # leaves out runs that aren't finished yet
            looks.append(r.plan["prompts"][p]["name"])
            sheet.append(paths)
    if sheet:
        picture_grid(os.path.join(r.out, "examples.jpg"), sheet, [name.replace(" (ours)", "") for name in names], looks)
    return bool(sheet)


def family_sheet(r: Results) -> bool:
    """For the same example pairs: the delivered portrait of the two-parent method next to its two parents."""
    titles, sheet = [], []
    for face, p in example_pairs(r.plan["faces"], r.plan["prompts"]):
        run = run_id("two_parents", face, p, 0)
        rows = r.steered[r.steered["run_id"] == run]
        if rows.empty:
            continue
        folder = os.path.join(r.out, "runs", run)
        steps = load_trace(os.path.join(folder, "trace.json"))["steps"]
        slot = winner = int(rows.loc[rows["select"].idxmax(), "slot"])
        swaps = []
        for s in reversed(steps):  # walk back through the family of the delivered portrait
            second, slot = s.get("light_from", [None] * len(s["parents"]))[slot], s["parents"][slot]
            if second:
                light, rest = steps[second[0]]["candidates"][second[1]], s["candidates"][slot]
                brings = light["components"]["lighting"] - rest["components"]["lighting"]
                swaps.append((brings, s["sampling_idx"], [light["thumb"], rest["thumb"]]))
        if swaps:
            _, step, thumbs = max(swaps)
            paths = [os.path.join(folder, t or "missing") for t in thumbs] + [os.path.join(folder, "final", f"{winner:02d}.png")]
            if all(os.path.exists(path) for path in paths):
                titles.append(f"{r.plan['prompts'][p]['name']}, step {step}")
                sheet.append(paths)
    if sheet:
        picture_grid(os.path.join(r.out, "families.jpg"), list(zip(*sheet)), titles, ["light from", "all else from", "finished child"])
    return bool(sheet)


def save_calibration(r: Results) -> None:
    """What all plain runs together teach about the judges, for making portraits of new people (see studio.py)."""
    traces = [t for ts in r.traces.values() for t in ts]
    known = Calibration(traces, fit_trust(traces))
    learned = {"plain_runs": len(traces), "time_steps": r.plan["time_steps"], "quality": "Aesthetic" if r.plan["laptop"] else "PickScore",
               "weights": known.weights(IMPORTANCE), "trust": asdict(known.trust), "parts": asdict(known.parts(IMPORTANCE))}
    with open(os.path.join(r.out, "calibration.json"), "w") as f:
        json.dump(learned, f, indent=1)


def main(out: Optional[str] = None) -> dict:
    r = Results(out or sys.argv[1])
    num = compute(r)
    num["examples"], num["families"] = example_sheet(r), family_sheet(r)
    charts(r, num)
    if not num["toy"]:
        save_calibration(r)
    page = write_markdown(r, num)
    with open(os.path.join(r.out, "numbers.json"), "w") as f:
        json.dump(num, f, indent=2, allow_nan=False)
    with open(os.path.join(r.out, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(page)
    print(page)
    return num


if __name__ == "__main__":
    main()
