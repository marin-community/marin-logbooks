"""Compare SFT loss and replay loss as eval predictors on the same checkpoints.

Run: uv run --no-project --with scipy python compare.py
"""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def pairs_right(loss, score):
    """Share of checkpoint pairs in which the lower loss has the higher score."""
    return np.mean([(loss[i] - loss[j]) * (score[i] - score[j]) < 0 for i, j in combinations(range(len(loss)), 2)])


def main():
    rows = [r for r in csv.DictReader((Path(__file__).parent / "points.csv").open()) if r["xr"]]
    micro = [r for r in rows if r["panel"] == "micro"]
    sweep = [r for r in rows if r["panel"] == "mini"]
    groups = {
        "Snowball recipes, Micro210": micro,
        "Snowball recipes with SFT loss < 0.60, Micro210": [r for r in micro if float(r["x"]) < 0.60],
        "Snowball Adam or RMSProp recipes, Micro210": [r for r in micro if r["series"] == "adam"],
        "Snowball learning-rate sweep, mini-eval": sweep,
        "Learning-rate sweep without Muon-H 1x": [r for r in sweep if r["label"] != "Muon-H banks at 1x"],
        "Mochi, mini-eval chat": [r for r in rows if r["panel"] == "mochi_mini"],
    }
    print("| Group | n | SFT ρ | Replay ρ | SFT pairs right | Replay pairs right |\n|---|---:|---:|---:|---:|---:|")
    for name, points in groups.items():
        sft, replay, score = (np.array([float(p[k]) for p in points]) for k in ("x", "xr", "y"))
        rho = [spearmanr(loss, score)[0] for loss in (sft, replay)]
        right = [pairs_right(loss, score) for loss in (sft, replay)]
        print(f"| {name} | {len(points)} | {rho[0]:+.2f} | {rho[1]:+.2f} | {right[0]:.0%} | {right[1]:.0%} |")


if __name__ == "__main__":
    main()
