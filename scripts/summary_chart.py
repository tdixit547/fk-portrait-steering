"""
What came out, in one picture: every method against the simplest alternative, which is to make 4 portraits and keep the best one.

    python scripts/summary_chart.py      # reads the numbers in docs/ and writes docs/summary.png
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.eval.report import GRID, INK, SOFT, chart_style, fmt  # noqa: E402

DROPS, KEEPS = ("#257de0", "drops weak portraits along the way"), ("#f47230", "drops nobody")
EDIT = ("#6b7280", "no steering, a simple edit")


def numbers(name: str) -> dict:
    with open(os.path.join(ROOT, "docs", name, "numbers.json")) as f:
        return json.load(f)


main, without = numbers("results"), numbers("no_faceid")
against_best_of_4 = lambda num, method: num["comparisons"][method]["best_of_4"]["overall"]
GROUPS = {
    "With FaceID": [
        ("Official steering", against_best_of_4(main, "official"), DROPS),
        ("Our steering: when + where", against_best_of_4(main, "two_parents"), DROPS),
        ("Four faces, one light", numbers("four_faces")["gain"]["overall"], KEEPS),
        ("Best light copied at the end", numbers("colours")["against"]["plain"]["shared"]["overall"], EDIT),
    ],
    "Without FaceID": [
        ("Official steering", against_best_of_4(without, "official"), DROPS),
        ("Our steering: when + where", against_best_of_4(without, "two_parents"), DROPS),
    ],
}

LABELS = 190  # room for the names on the left, in points
plt = chart_style()
rows = sum(len(group) + 1 for group in GROUPS.values())
fig, ax = plt.subplots(figsize=(9, 0.42 * rows + 1.25))
y, seen = 0.0, set()
for title, group in GROUPS.items():
    ax.annotate(title, (0, y), (-LABELS, 0), xycoords=("axes fraction", "data"), textcoords="offset points", va="center", fontsize=10, fontweight="bold", color=INK)
    for name, c, (colour, meaning) in group:
        y -= 1
        ax.annotate(name, (0, y), (-LABELS, 0), xycoords=("axes fraction", "data"), textcoords="offset points", va="center", fontsize=10, color=INK)
        ax.plot([c["low"], c["high"]], [y, y], color=colour, linewidth=2, solid_capstyle="round")
        ax.plot([c["diff"]], [y], "o", color=colour, markersize=9, markeredgecolor="white", markeredgewidth=1.5, label=None if meaning in seen else meaning)
        ax.annotate(fmt(c), (1, y), (10, 0), xycoords=("axes fraction", "data"), textcoords="offset points", va="center", fontsize=9, color=INK)
        seen.add(meaning)
    y -= 1.2
ax.axvline(0, color=INK, linewidth=1)
ax.set(ylim=(y + 0.6, 0.6), yticks=[], xlabel="difference in the overall mark, in standard deviations (95% interval)")
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.1f}" if abs(x) > 1e-9 else "0 = the best of 4")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.36, 0.99), ncols=3, fontsize=9, labelcolor=SOFT)
fig.text(0.012, 0.975, "Does it beat making 4 portraits and keeping the best?", va="top", fontsize=12, color=INK)
fig.subplots_adjust(left=(LABELS + 8) / 72 / 9, right=0.79, top=0.83, bottom=0.16)
fig.savefig(os.path.join(ROOT, "docs", "summary.png"), dpi=160, facecolor="white")
print("docs/summary.png")
