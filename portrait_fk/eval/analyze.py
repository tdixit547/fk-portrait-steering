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


def plot_scaling(df: pd.DataFrame, out_dir: str) -> None:
    import matplotlib.pyplot as plt

    df = df.assign(method=np.where(df["cfg_use_smc"].astype(str) == "True", "FK", "best-of-N"))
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
    plot_scaling(df, os.path.dirname(path))
