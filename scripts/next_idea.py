"""
The next experiment, calculated before anyone runs it: keep all 4 faces to the end, give each one the best light of the four
at 60% of the way, and choose when every judge can see. How much better is that than the best of the same 4 portraits as they are?

    python scripts/next_idea.py

This is a calculation, not a result. It takes the 96 plain runs in docs/results/images.csv and assumes what the swap test
measured on the full model (docs/two_parents_full_model): how much of the light arrives, and what the swap costs.
"""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARRIVES, COST = 0.69, {"identity": 0.02, "quality": 0.09}  # share of the light; costs in standard deviations between plain portraits
IMPORTANCE = {"identity": 2, "lighting": 1, "quality": 1}  # of the marks, as in the experiment

images = pd.read_csv(os.path.join(ROOT, "docs", "results", "images.csv"))
plain = images[images["method"] == "plain"]
with open(os.path.join(ROOT, "configs", "calibration_gpu.json")) as f:
    weights = json.load(f)["weights"]
sd = {c: np.sqrt(plain.groupby(["face", "prompt_idx"])[c].var().mean()) for c in plain.columns if c.startswith(("steer_", "judge_"))}


def steering_score(run: pd.DataFrame) -> pd.Series:
    return sum(w * run[f"steer_{k}"] for k, w in weights.items())


def mark(portrait: pd.Series) -> float:
    return sum(i * portrait[f"judge_{k}"] / sd[f"judge_{k}"] for k, i in IMPORTANCE.items()) / sum(IMPORTANCE.values())


gains = []
for (face, look, _), run in plain.groupby(["face", "prompt_idx", "seed"]):
    relit = run.copy()
    arrives = ARRIVES * (run["steer_lighting"].max() - run["steer_lighting"])
    worth_it = weights["lighting"] * arrives > sum(weights[k] * c * sd[f"steer_{k}"] for k, c in COST.items())
    for who in ("steer", "judge"):
        relit[f"{who}_lighting"] += arrives.where(worth_it, 0)
        for k, c in COST.items():
            relit[f"{who}_{k}"] -= np.where(worth_it, c * sd[f"{who}_{k}"], 0)
    best, best_relit = run.loc[steering_score(run).idxmax()], relit.loc[steering_score(relit).idxmax()]
    gains.append({"face": face, "look": look, "gain": mark(best_relit) - mark(best)})

gain = pd.DataFrame(gains).groupby(["face", "look"])["gain"].mean()
half = stats.t.ppf(0.975, len(gain) - 1) * gain.sem()
print(f"Four faces, one shared light, against the best of the same 4 portraits: {gain.mean():+.2f} standard deviations "
      f"({gain.mean() - half:+.2f} to {gain.mean() + half:+.2f}), better in {(gain > 0).mean():.0%} of {len(gain)} pairs of face and look. A calculation, not a result.")
