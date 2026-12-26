"""
Turn an experiment folder into numbers: RESULTS.md, numbers.json, two charts and a picture sheet.

    python -m portrait_fk.eval.report runs/main

Works on unfinished experiments too (the page is then marked INTERIM). The main comparison is
fixed in advance: trust vs official steering, on the overall mark. Trust vs steady steering
shows how much of that comes from the new idea itself.

Units: a mark of +1.0 means "one standard deviation better than a typical plain image of the
same face and prompt". Intervals are 95% t-intervals over face-prompt pairs, seeds averaged first.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from portrait_fk.eval.experiment import IMPORTANCE, calibrate, example_pairs, run_id
from portrait_fk.eval.metrics import best_of_k, total_score
from portrait_fk.tracing import final_components, load_trace
from portrait_fk.trust import fit_trust, step_components, within_run_corr

NAMES = {"identity": "Likeness", "lighting": "Lighting", "quality": "Quality", "overall": "Overall"}
METHOD_NAMES = {
    "official": "Official steering", "steady": "Steady steering", "trust": "Trust steering (ours)",
    "trust_diverse": "Trust + diversity penalty",
}
PAIR = ["face", "prompt_idx"]


class Results:
    """Everything the report needs, computed from one experiment folder."""

    def __init__(self, out: str):
        self.out = out
        with open(os.path.join(out, "plan.json")) as f:
            self.plan = json.load(f)
        df = pd.read_csv(os.path.join(out, "images.csv"))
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
        self.weights = {face: weigh(IMPORTANCE) for face, (_, weigh) in self.calibration.items()}

        # Steering score decides which image is delivered; the independent marks say how good it is.
        df["select"] = 0.0
        for face, w in self.weights.items():
            rows = df["face"] == face
            df.loc[rows, "select"] = total_score({k: df.loc[rows, f"steer_{k}"] for k in IMPORTANCE}, w)
        # Marks in units of the spread between plain images of the same face and prompt.
        groups = plain.groupby(PAIR)
        for k in self.marks:
            centre = groups[f"judge_{k}"].mean().rename("centre")
            spread = np.sqrt(groups[f"judge_{k}"].var().mean())
            df[k] = (df[f"judge_{k}"] - df.join(centre, on=PAIR)["centre"]) / spread
        total = sum(IMPORTANCE[k] for k in self.marks)
        df["overall"] = sum(IMPORTANCE[k] * df[k] for k in self.marks) / total
        self.pool = df[df["method"] == "plain"]
        steered = df[df["method"] != "plain"]
        self.steered = steered
        self.delivered = steered.loc[steered.groupby("run_id")["select"].idxmax()]
        self.methods = [m for m in METHOD_NAMES if m in set(self.delivered["method"])]

    # ---- comparisons -------------------------------------------------------------------------
    def plain_best_of(self, k: float, column: str) -> pd.Series:
        """Expected value for each face-prompt pair when the best of k plain images is delivered."""
        return pd.Series({p: best_of_k(g["select"], g[column], k) for p, g in self.pool.groupby(PAIR)})

    def of(self, method: str, column: str) -> pd.Series:
        return self.delivered[self.delivered["method"] == method].groupby(PAIR)[column].mean()

    def versus(self, method: str, other: str, column: str) -> dict:
        """`other` is another method (matched on face, prompt and seed) or 'best_of_<k>'."""
        if other.startswith("best_of_"):
            diff = (self.of(method, column) - self.plain_best_of(float(other[8:]), column)).dropna()
            return {**interval(diff), "win_rate": float((diff > 0).mean())}
        wide = self.delivered.pivot(index=PAIR + ["seed"], columns="method", values=column)
        diff = (wide[method] - wide[other]).dropna()
        # Identical outcomes (nothing was resampled differently) count as half a win.
        return {**interval(diff.groupby(level=PAIR).mean()), "win_rate": float(((diff > 0) + 0.5 * (diff == 0)).mean()), "runs": len(diff)}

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

    def early_ranking(self) -> Dict[int, Dict[str, float]]:
        """
        How well does the combined early score rank the finished images, taken at face value and
        translated by trust? The trust used for a face never saw that face.
        """
        out = {}
        for step in self.trust_curves():
            raw, translated, final = [], [], []
            for face, traces in self.traces.items():
                table, w = self.calibration[face][0], self.weights[face]
                for t in traces:
                    early = {k: v for k, v in step_components(t, step).items() if k in IMPORTANCE}
                    raw.append(total_score(early, w))
                    translated.append(total_score(table.predict(step, early), w))
                    final.append(total_score(final_components(t), w))
            out[step] = {"face_value": within_run_corr(raw, final), "trust": within_run_corr(translated, final)}
        return out

    def cost(self, method: str) -> dict:
        runs = self.steered[self.steered["method"] == method].drop_duplicates("run_id")
        denoise = (runs["wall_seconds"] - runs["check_seconds"]).mean()
        return {"seconds_per_portrait": float(runs["wall_seconds"].mean()), "extra_time": float(runs["check_seconds"].mean() / denoise)}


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
        "toy": r.plan["toy"], "runs_done": r.runs_done, "runs_planned": r.runs_planned,
        "pairs": len(r.plan["faces"]) * len(r.plan["prompts"]), "particles": n,
        "trust_curves": r.trust_curves(), "early_ranking": r.early_ranking(),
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
            plain_equivalent=r.plain_equivalent(m), families=float(all_runs["families"].mean()),
            no_face=float(1 - runs["judge_face_found"].mean()), **r.cost(m),
        )
        # Fair on time as well as on image count: checking previews costs extra seconds.
        same_time = n * (1 + numbers["delivered"][m]["extra_time"])
        timed = [] if r.plan["toy"] or same_time > r.pool_size else [f"best_of_{same_time:.2f}"]
        others = [f"best_of_{n}"] + timed + r.methods[: r.methods.index(m)]
        numbers["comparisons"][m] = {o: {c: r.versus(m, o, c) for c in columns} for o in others}
    pool_faces = r.pool["judge_face_found"]
    numbers["no_face_plain"] = float(1 - pool_faces.mean())
    return numbers


# ---- writing it up -----------------------------------------------------------------------------
def fmt(c: dict) -> str:
    return f"{c['diff'] + 0.0:+.2f} ({c['low']:+.2f} to {c['high']:+.2f})"


def write_markdown(r: Results, num: dict) -> str:
    n, L = num["particles"], []
    add = L.append
    add("# Results")
    if num["toy"]:
        add("\n> **Toy rehearsal.** Cartoon portraits from an exact mini-model, made on a laptop. These numbers show that the "
            "method and this report work. They are not results about real portraits.")
    if num["runs_done"] < num["runs_planned"]:
        add(f"\n> **INTERIM:** {num['runs_done']} of {num['runs_planned']} planned runs are finished. Don't quote these as final.")
    if num["pairs"] < 10:
        add(f"\n> **Too small to conclude anything:** only {num['pairs']} face-prompt pairs. This checks that everything runs.")

    trust = num["comparisons"].get("trust", {})
    add("\n## The main result\n")
    if "official" in trust:
        c = trust["official"]["overall"]
        add(f"Trust steering vs the official recipe, overall mark: **{fmt(c)}** standard deviations, i.e. **{verdict(c)}**. "
            f"Its portrait was better in **{c['win_rate']:.0%}** of {c['runs']} matched runs.")
        if "steady" in trust:
            c = trust["steady"]["overall"]
            add(f"\nThe new idea alone (trust vs the same steering without it): **{fmt(c)}**, i.e. **{verdict(c)}**. "
                f"It won {c['win_rate']:.0%} of {c['runs']} matched runs.")
    else:
        add("The main comparison (trust vs official) has no finished runs yet.")

    add("\n## Headline numbers\n\n| What | Number |\n|---|---|")
    for m in r.methods:
        eq = num["delivered"][m]["plain_equivalent"]
        size = f"more than {r.pool_size}" if eq is None else f"about {eq:.0f}"
        add(f"| {METHOD_NAMES[m]} with {n} images is as good as picking the best of | **{size}** plain images |")
    for k in IMPORTANCE:
        seen = next((s for s in num["trust_curves"] if all(v[k] >= 0.5 for t, v in num["trust_curves"].items() if t >= s)), None)
        add(f"| The {NAMES[k].lower()} judge can be relied on (correlation 0.5 or more) from | step **{seen}** of {r.plan['time_steps']} |")
    if not num["toy"]:
        for m in r.methods:
            add(f"| {METHOD_NAMES[m]}: time per run of {n} images | {num['delivered'][m]['seconds_per_portrait']:.0f} s "
                f"({num['delivered'][m]['extra_time']:.0%} more than plain) |")

    add("\n## The delivered portrait\n\nLikeness and quality are marked by models that take no part in steering. Lighting is a direct "
        "measurement of the pixels (0 = on target), so there is no judge to fool.\n")
    add("| Method | " + " | ".join(NAMES[k] for k in r.marks) + " | Overall (SD) | Families left | No face found |")
    add("|---|" + "---|" * (len(r.marks) + 3))
    for name, v in num["delivered"].items():
        families = f"{v['families']:.1f} of {n}" if "families" in v else ""
        no_face = f"{v.get('no_face', num['no_face_plain'] if name == 'one plain image' else float('nan')):.0%}"
        add(f"| {METHOD_NAMES.get(name, name)} | " + " | ".join(f"{v[k]:.3f}" for k in r.marks)
            + f" | {round(v['overall'], 2) + 0.0:+.2f} | {families} | {'' if 'nan' in no_face else no_face} |")
    add("\n![best of k](best_of_k.png)")
    if num["examples"]:
        add("\n![examples](examples.png)\n\nNot hand-picked: always the first seed, and one prompt per face in a fixed order.")

    add("\n## Differences with 95% intervals\n\nIn standard deviations. An interval that includes 0 means no clear difference.\n")
    add("| Comparison | " + " | ".join(NAMES[k] for k in r.marks + ["overall"]) + " | Wins | Verdict |")
    add("|---|" + "---|" * (len(r.marks) + 3))
    for m, others in num["comparisons"].items():
        for other, cols in others.items():
            if other.startswith("best_of_"):
                k = float(other[8:])
                label = f"best of {k:.0f} plain" if k == n else f"best of {k:.1f} plain (same time)"
            else:
                label = METHOD_NAMES[other].lower()
            add(f"| {METHOD_NAMES[m]} vs {label} | " + " | ".join(fmt(cols[c]) for c in r.marks + ["overall"])
                + f" | {cols['overall']['win_rate']:.0%} | {verdict(cols['overall'])} |")

    add("\n## When can each judge see?\n\nCorrelation between a judge's score on the preview and its score on the finished image, "
        "among images of the same run. 1 = the early score already ranks the images correctly.\n")
    add("![trust curves](trust_curves.png)\n")
    add("| Step | " + " | ".join(NAMES[k] for k in IMPORTANCE) + " | All, at face value | All, with trust |")
    add("|---|" + "---|" * (len(IMPORTANCE) + 2))
    for s, v in num["trust_curves"].items():
        e = num["early_ranking"][s]
        add(f"| {s} | " + " | ".join(f"{v[k]:.2f}" for k in IMPORTANCE) + f" | {e['face_value']:.2f} | {e['trust']:.2f} |")

    add(f"\n## How to read this\n\n- {num['pairs']} face-prompt pairs. Pairs that share a face aren't fully independent, so the intervals are a little too narrow.\n"
        "- Overall counts likeness twice as much as lighting and quality, the same as during steering.\n"
        "- Trust vs official was chosen as the main comparison in advance. Treat the other rows as supporting evidence.\n"
        "- Steady steering keeps the selection pressure constant, which is a known technique. The new part of trust steering is that each judge "
        "counts only as much as its early scores have earned.\n"
        "- Families left: how many of the first candidates still have descendants. 1 means the final images are variations of one portrait.")
    return "\n".join(L) + "\n"


def charts(r: Results, num: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid = "#191919", "#666666", "#e4e4e4"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "text.color": ink, "axes.spines.top": False, "axes.spines.right": False})
    note = "Toy rehearsal, not real portraits" if num["toy"] else ""

    def finish(fig, ax, title, name):
        ax.set_title(title, loc="left", fontsize=11, color=ink, pad=12)
        ax.grid(axis="y", color=grid, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        if note:
            fig.text(0.99, 0.01, note, ha="right", fontsize=8, color=soft)
        fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
        fig.savefig(os.path.join(r.out, name), dpi=160, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    steps = list(num["trust_curves"])
    for k, colour in zip(IMPORTANCE, ("#257de0", "#f47230", "#00b894")):
        ax.plot(steps, [num["trust_curves"][s][k] for s in steps], color=colour, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=NAMES[k])
    ax.set(xlabel=f"denoising step (of {r.plan['time_steps']})", ylabel="correlation with final score", ylim=(min(0, ax.get_ylim()[0]), 1.04))
    ax.legend(frameon=False, loc="lower right")
    finish(fig, ax, "How early can each judge be believed?", "trust_curves.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ks = list(num["plain_curve"])
    ax.plot(ks, list(num["plain_curve"].values()), color="#9a9a9a", linewidth=2, label="Best of k plain images")
    for m, colour in zip(r.methods, ("#257de0", "#f47230", "#00b894", "#f2a600")):
        y = num["delivered"][m]["overall"]
        ax.plot([num["particles"]], [y], "o", color=colour, markersize=10, markeredgecolor="white", markeredgewidth=2, label=f"{METHOD_NAMES[m]}: {y:+.2f}")
    ax.set_xscale("log", base=2)
    ticks = [k for k in (1, 2, 4, 8, 16, 32) if k <= r.pool_size]
    ax.set_xticks(ticks, [str(k) for k in ticks])
    ax.set(xlabel="images generated", ylabel="overall mark (SD)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    finish(fig, ax, f"What {num['particles']} steered images are worth", "best_of_k.png")


def example_sheet(r: Results) -> bool:
    """The delivered portraits side by side, for the fixed example pairs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    def delivered(rows, run):
        rows = rows[rows["run_id"] == run]
        return "" if rows.empty else os.path.join(r.out, "runs", run, "final", f"{int(rows.loc[rows['select'].idxmax(), 'slot']):02d}.png")

    names = ["target" if r.plan["toy"] else "reference face", f"best of {r.plan['particles']} plain"] + [METHOD_NAMES[m] for m in r.methods]
    sheet = []
    for face, p in example_pairs(r.plan["faces"], r.plan["prompts"]):
        paths = [os.path.join(r.out, "targets", f"{face}.png"), delivered(r.pool, run_id("plain", face, p, 1000))]
        paths += [delivered(r.steered, run_id(m, face, p, 0)) for m in r.methods]
        if all(os.path.exists(path) for path in paths):  # leaves out runs that aren't finished yet
            sheet.append(paths)
    if not sheet:
        return False
    fig, axes = plt.subplots(len(sheet), len(names), figsize=(1.7 * len(names), 1.7 * len(sheet) + 0.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        ax.set_title(name.replace(" (ours)", ""), fontsize=9, color="#191919")
    for ax, path in zip(axes.flat, (path for paths in sheet for path in paths)):
        ax.imshow(Image.open(path).convert("RGB").resize((256, 256)))
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(r.out, "examples.png"), dpi=130, facecolor="white")
    plt.close(fig)
    return True


def main(out: Optional[str] = None) -> dict:
    r = Results(out or sys.argv[1])
    num = compute(r)
    num["examples"] = example_sheet(r)
    charts(r, num)
    page = write_markdown(r, num)
    with open(os.path.join(r.out, "numbers.json"), "w") as f:
        json.dump(num, f, indent=2, allow_nan=False)
    with open(os.path.join(r.out, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(page)
    print(page)
    return num


if __name__ == "__main__":
    main()
