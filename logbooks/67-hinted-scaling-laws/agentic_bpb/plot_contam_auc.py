"""Contamination SFT arms: AgenticBPB (top row) against hinted OlympiadBench AUC (bottom row).

AUC is the trapezoid area under accuracy vs hint level H in [0, 1] (H=0 is the unhinted cell), computed per problem
for truncation and for masking and then averaged over the two methods. Paired bootstrap over the 655 problems.

Usage: python plot_contam_auc.py <table_contam.csv> <mix25 results dir> <snowflake results dir> <out png>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_contam_two_rows import BOOTSTRAPS, DOSE, EXCLUDED_PROBLEMS, INK, LADDERS, TOT_X, bpb_effects, draw, olympiad_paths

METHODS = ("truncation", "masking")


def problem_auc(paths: list[Path]) -> pd.DataFrame:
    """Per-problem AUC for each hint method, plus their mean and the unhinted and H=1 masking accuracies."""
    frame = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in paths if p.exists()])
    frame = frame[~frame["problem_id"].isin(EXCLUDED_PROBLEMS)].drop_duplicates(["method", "hint", "problem_id"], keep="last")
    frame["accuracy"] = frame["passed"].map(lambda t: t.count("1") / max(1, len(t) - t.count("E")))
    frame["hint"] = frame["hint"].round(2)
    unhinted = frame[frame["method"] == "none"].set_index("problem_id")["accuracy"]
    out = pd.DataFrame({"unhinted": unhinted})
    for method in METHODS:
        grid = frame[frame["method"] == method].pivot(index="problem_id", columns="hint", values="accuracy").reindex(unhinted.index)
        grid.insert(0, 0.0, unhinted)
        hints = grid.columns.to_numpy(dtype=float)
        assert len(hints) == 11 and not grid.isna().any().any(), (paths[0].name, method, len(hints))
        out[method] = np.trapezoid(grid.to_numpy(), hints, axis=1)
    out["auc"] = out[list(METHODS)].mean(axis=1)
    return out


def effects(ladder: str, results: Path, column: str) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for width in LADDERS[ladder][1]:
        clean = problem_auc(olympiad_paths(ladder, results, width, "clean"))
        draws = rng.integers(0, len(clean), size=(BOOTSTRAPS, len(clean)))
        c = clean[column].to_numpy()
        for arm in [*DOSE, *TOT_X]:
            a = problem_auc(olympiad_paths(ladder, results, width, arm)).reindex(clean.index)[column].to_numpy()
            rel = 100 * (a[draws].mean(axis=1) / c[draws].mean(axis=1) - 1)
            point = 100 * (a.mean() / c.mean() - 1)
            lo, hi = np.percentile(rel, [2.5, 97.5])
            out[(width, arm)] = (point, lo, hi)
            print(f"{ladder} d{width} {arm} {column}: clean {c.mean():.4f} arm {a.mean():.4f} rel {point:+.1f}% [{lo:+.1f}, {hi:+.1f}]")
    return out


def main() -> None:
    table = pd.read_csv(sys.argv[1])
    results = {"m25": Path(sys.argv[2]), "sf": Path(sys.argv[3])}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), sharey="row")
    for col, (ladder, (title, widths)) in enumerate(LADDERS.items()):
        draw(axes[0, col], bpb_effects(table, ladder), widths)
        axes[0, col].set_title(title, fontsize=10, loc="left", color=INK)
        draw(axes[1, col], effects(ladder, results[ladder], "auc"), widths)
        axes[1, col].set_xlabel("number corruption rate                                   train-on-test leak", color=INK)
        for column in METHODS:
            effects(ladder, results[ladder], column)
    axes[0, 0].set_ylabel("AgenticBPB change (%)", color=INK)
    axes[1, 0].set_ylabel("OlympiadBench hint AUC change (%)", color=INK)
    fig.suptitle("Contamination SFT arms: AgenticBPB and OlympiadBench hint AUC (mean of truncation and masking), change vs clean SFT",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(sys.argv[4], dpi=150)
    print("wrote", sys.argv[4])


if __name__ == "__main__":
    main()
