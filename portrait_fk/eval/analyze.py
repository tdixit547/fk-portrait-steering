"""
Summarise a sweep's results.csv.

    python -m portrait_fk.eval.analyze runs/sweep1/results.csv

Prints mean ± 95% CI per config, and writes particle-scaling plots
(selected identity / quality vs N for FK vs best-of-N) next to the CSV.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

KEY_METRICS = [
    "selected_identity", "selected_vibe", "selected_pickscore", "selected_imagereward",
    "identity_mean", "clip_pairwise_sim", "unique_lineages", "face_detect_rate", "wall_seconds",
]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in KEY_METRICS if m in df.columns]
    g = df.groupby("config")[metrics]
    mean, sem, n = g.mean(), g.sem(), g.size()
    out = mean.round(3).astype(str) + " ± " + (1.96 * sem).round(3).astype(str)
    out.insert(0, "n_runs", n)
    return out


def paired_vs_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean difference from best-of-N, matched on (face, prompt, seed, N). Seeds of the
    same face/prompt are averaged first, so the CI's sample size is the number of
    face-prompt pairs, not runs. With few pairs these intervals are only indicative.
    """
    from scipy import stats

    unit, match = ["face", "prompt_idx"], ["face", "prompt_idx", "seed", "cfg_num_particles"]
    steered = df["cfg_use_smc"].astype(str) == "True"
    rows = []
    for metric in [m for m in KEY_METRICS if m in df.columns and m != "wall_seconds"]:
        merged = df[steered].merge(df[~steered][match + [metric]], on=match, suffixes=("", "_base"))
        merged["diff"] = merged[metric] - merged[metric + "_base"]
        for config, sub in merged.groupby("config"):
            d = sub.groupby(unit)["diff"].mean().dropna()
            n = len(d)
            half = stats.t.ppf(0.975, n - 1) * d.sem() if n > 1 else np.nan
            rows.append({"config": config, "metric": metric, "diff": d.mean(), "ci_low": d.mean() - half,
                         "ci_high": d.mean() + half, "n_pairs": n, "win_rate": (sub["diff"] > 0).mean()})
    return pd.DataFrame(rows)


def plot_scaling(df: pd.DataFrame, out_dir: str) -> None:
    import matplotlib.pyplot as plt

    steered = df["cfg_use_smc"].astype(str) == "True"
    # one line per setting, so different lambdas/potentials/diversity weights are never averaged together
    df = df.assign(method=np.where(steered, df["config"].str.replace(r"^fk_n\d+_", "FK ", regex=True), "best-of-N"))
    for metric in [m for m in ("selected_identity", "selected_vibe", "selected_pickscore") if m in df.columns]:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for method, sub in df.groupby("method"):
            s = sub.groupby("cfg_num_particles")[metric].agg(["mean", "sem"])
            ax.errorbar(s.index, s["mean"], yerr=1.96 * s["sem"], marker="o", capsize=3, label=method)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("particles (N)")
        ax.set_ylabel(metric)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"scaling_{metric}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    path = sys.argv[1]
    df = pd.read_csv(path)
    pd.set_option("display.width", 200)
    print(summarise(df).to_string())
    paired = paired_vs_baseline(df)
    print("\nPaired difference vs best-of-N (same face, prompt, seed and N):")
    print(paired.round(3).to_string(index=False))
    paired.to_csv(os.path.join(os.path.dirname(path), "paired.csv"), index=False)
    plot_scaling(df, os.path.dirname(path))
