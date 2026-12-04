"""
Shared plotting and table helpers for the experiment scripts (Student B).

Every exp_*.py script writes its figure to figures/ and its numbers to
results/ as both a markdown table (paste into the report) and a CSV (so the
numbers can be re-read without re-running an experiment that takes minutes).

One consistent style everywhere, set here rather than repeated in each script.
"""

from __future__ import annotations

import csv
import os
from typing import Sequence

import matplotlib
matplotlib.use("Agg")                       # no display in a terminal or CI
import matplotlib.pyplot as plt

FIG_DIR = "figures"
RESULT_DIR = "results"

# One colour per agent, used in every figure so the reader learns them once.
COLOURS = {
    "Uniform": "#9a9a9a",
    "Heuristic": "#d08a3e",
    "PerPlayerBayes": "#3b7dd8",
    "JointBayes-v1": "#7bb3f0",
    "JointBayes-v2": "#b07ad8",
    "JointBayes-v3": "#2a9d6f",
    "JointBayes": "#1a6b4a",
}

plt.rcParams.update({
    "figure.figsize": (7.0, 4.4),
    "figure.dpi": 140,
    "font.size": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def colour_for(name: str) -> str:
    return COLOURS.get(name, "#555555")


def ensure_dirs() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)


def save_fig(fig, name: str) -> str:
    """Save to figures/<name>.png and report where it went."""
    ensure_dirs()
    path = os.path.join(FIG_DIR, f"{name}.png")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")
    return path


def save_table(rows: Sequence[dict], name: str, headers: Sequence[str] | None = None) -> None:
    """Write rows to results/<name>.csv and results/<name>.md.

    The markdown version is meant to be pasted straight into the report, so the
    columns are already in a sensible order and the numbers already rounded.
    """
    if not rows:
        print(f"  (no rows for {name})")
        return
    ensure_dirs()
    headers = list(headers or rows[0].keys())

    csv_path = os.path.join(RESULT_DIR, f"{name}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)

    md_path = os.path.join(RESULT_DIR, f"{name}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |\n")

    print(f"  table  -> {csv_path} and {md_path}")


def fmt(x: float, places: int = 3) -> str:
    return "-" if x is None else f"{x:.{places}f}"


def fmt_ci(ci: tuple[float, float]) -> str:
    lo, hi = ci
    if lo != lo or hi != hi:                # nan
        return "-"
    return f"[{lo:.3f}, {hi:.3f}]"