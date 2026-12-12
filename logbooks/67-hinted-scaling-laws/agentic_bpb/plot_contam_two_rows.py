"""Contamination SFT arms, two rows: AgenticBPB (top) and hinted OlympiadBench (bottom), relative change vs clean SFT.

Top row reads the AgenticBPB effects table. Bottom row computes accuracy at one hint cell (default masking, H=1.0) from
the per-problem result CSVs, first-seed arms, 655 problems, with a paired bootstrap over problems.

Usage: python plot_contam_two_rows.py <table_contam.csv> <mix25 results dir> <snowflake results dir> <out png> [method hint]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXCLUDED_PROBLEMS = {2255, 2276, 2341}
COLORS = {512: "#2a78d6", 768: "#1fae7a", 1024: "#ec6a35", 1536: "#8a5bd6"}
DOSE = {"num25": 25, "num50": 50, "num75": 75, "num100": 100}
TOT_X = {"tot1x": 125, "tot4x": 140, "tot16x": 155}
LADDERS = {"m25": ("Mix25 ladder (full SFT budget)", [512, 768, 1024, 1536]), "sf": ("Snowflake ladder (10% SFT budget)", [512, 768, 1024])}
INK, MUTED, GRID = "#1f1f1c", "#6b6a65", "#e4e3de"
BOOTSTRAPS = 2000


def problem_accuracy(paths: list[Path], method: str, hint: float) -> pd.Series:
    frame = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in paths if p.exists()])
    cell = frame[(frame["method"] == method) & np.isclose(frame["hint"], hint) & ~frame["problem_id"].isin(EXCLUDED_PROBLEMS)]
    cell = cell.drop_duplicates("problem_id", keep="last").set_index("problem_id")
    return cell["passed"].map(lambda trials: trials.count("1") / max(1, len(trials) - trials.count("E")))


def olympiad_paths(ladder: str, results: Path, width: int, arm: str) -> list[Path]:
    if ladder == "m25":
        stem = f"mix25_sft_d{width}" if arm == "clean" else f"contam_d{width}_{'tot' if arm == 'tot16x' else arm}"
    else:
        stem = f"snowflake_contam_d{width}_{arm}"
    return [results / f"{stem}.csv", results / f"{stem}.fill.csv"]


def olympiad_effects(ladder: str, results: Path, method: str, hint: float) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for width in LADDERS[ladder][1]:
        clean = problem_accuracy(olympiad_paths(ladder, results, width, "clean"), method, hint)
        draws = rng.integers(0, len(clean), size=(BOOTSTRAPS, len(clean)))
        for arm in [*DOSE, *TOT_X]:
            scores = problem_accuracy(olympiad_paths(ladder, results, width, arm), method, hint).reindex(clean.index)
            assert scores.notna().all(), (ladder, width, arm, int(scores.isna().sum()))
            a, c = scores.to_numpy(), clean.to_numpy()
            rel = 100 * (a[draws].mean(axis=1) / c[draws].mean(axis=1) - 1)
            point = 100 * (a.mean() / c.mean() - 1)
            out[(width, arm)] = (point, *np.percentile(rel, [2.5, 97.5]))
            print(f"{ladder} d{width} {arm}: clean {c.mean():.4f} arm {a.mean():.4f} rel {point:+.1f}%")
    return out


def bpb_effects(table: pd.DataFrame, ladder: str) -> dict:
    rows = table[(table["ladder"] == ladder) & (table["metric"] == "bpb_tool_args")]
    return {(int(r.width), r.arm): (100 * r.relative, 100 * r.relative_lo, 100 * r.relative_hi) for r in rows.itertuples()}


def draw(ax, effects: dict, widths: list[int]) -> None:
    for i, width in enumerate(widths):
        color = COLORS[width]
        points = [(0, 0.0, 0.0, 0.0)] + [(dose, *effects[(width, arm)]) for arm, dose in DOSE.items() if (width, arm) in effects]
        xs, ys, lo, hi = map(np.array, zip(*points, strict=True))
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=color, marker="o", ms=5, lw=1.6, capsize=2, label=f"d{width}")
        for arm, x in TOT_X.items():
            if (width, arm) not in effects:
                continue
            y, lo1, hi1 = effects[(width, arm)]
            ax.errorbar(x + (i - 1.5) * 2.2, y, yerr=[[y - lo1], [hi1 - y]], color=color, marker="D", ms=5, capsize=2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(112, color=GRID, lw=1)
    ax.set_xticks([0, 25, 50, 75, 100, *TOT_X.values()], ["clean", "25%", "50%", "75%", "100%", "1x", "4x", "16x"])
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="best")


def main() -> None:
    table = pd.read_csv(sys.argv[1])
    results = {"m25": Path(sys.argv[2]), "sf": Path(sys.argv[3])}
    method = sys.argv[5] if len(sys.argv) > 5 else "masking"
    hint = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    cell = "unhinted" if method == "none" else f"{method} H={hint:g}"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), sharey="row")
    for col, (ladder, (title, widths)) in enumerate(LADDERS.items()):
        draw(axes[0, col], bpb_effects(table, ladder), widths)
        axes[0, col].set_title(title, fontsize=10, loc="left", color=INK)
        draw(axes[1, col], olympiad_effects(ladder, results[ladder], method, hint), widths)
        axes[1, col].set_xlabel("number corruption rate                                   train-on-test leak", color=INK)
    axes[0, 0].set_ylabel("AgenticBPB change (%)", color=INK)
    axes[1, 0].set_ylabel(f"OlympiadBench accuracy change (%), {cell}", color=INK)
    fig.suptitle("Contamination SFT arms: AgenticBPB and hinted OlympiadBench, relative change vs clean SFT (95% bootstrap bars)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(sys.argv[4], dpi=150)
    print("wrote", sys.argv[4])


if __name__ == "__main__":
    main()
