"""Hint curves for the Mix25 ladder at each training stage (base, LCE, SFT), paper style.

Layout: rows = hint method (truncation, masking); columns = stage. One coloured line per model size, so each
column is directly comparable with the base-ladder plot. A second figure overlays the three stages per rung.
655-problem population (percent-answer problems excluded); bands are 95% CIs over problems.

Usage: python plot_stage_hint_curves.py <out dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

T = Path("/Users/dml/.claude/jobs/d6afba72/tmp")
EXCLUDED = {2255, 2276, 2341}
SIZES = [("d512", "d512"), ("d768", "d768"), ("d1024", "d1024")]
STAGES = [("base", "Base (4K)", T / "olymp/results", "mix25_"), ("lce", "After LCE (65K)", T / "lcesft/results", "mix25_lce_"), ("sft", "After SFT", T / "lcesft/results", "mix25_sft_")]
METHODS = [("truncation", "Truncation"), ("masking", "Masking")]
GRID = "#e4e3de"
# Mochi's unhinted OlympiadBench accuracy on the same 655 problems (32 trials), the forecast target per stage.
# Mochi base is the post-65K checkpoint, so it is the target for both the base and LCE columns.
TARGETS = {
    "base": [(0.378, "Mochi base 0.378", "--")],
    "lce": [(0.378, "Mochi base 0.378", "--")],
    "sft": [(0.419, "Mochi-SFT, completion 0.419", "--"), (0.607, "Mochi-SFT, chat (lower bound) 0.607", ":")],
}
STAGE_STYLE = {"base": ("#6b6a64", ":"), "lce": ("#2a78d6", "-"), "sft": ("#eb6834", "--")}


def load() -> pd.DataFrame:
    frames = []
    for stage, _, directory, prefix in STAGES:
        for path in sorted(directory.glob(f"{prefix}d*.csv")):
            if "_chat" in path.name or path.stat().st_size == 0:
                continue
            frame = pd.read_csv(path, dtype={"passed": str})
            frame["size"] = frame["model"].str.removeprefix(prefix)
            if stage == "base" and frame["size"].str.contains("_").any():
                continue
            frame["stage"] = stage
            frames.append(frame)
    table = pd.concat(frames).dropna(subset=["passed"])
    table["problem_id"] = table["problem_id"].astype(int)
    table = table[~table["problem_id"].isin(EXCLUDED) & table["size"].isin([s for s, _ in SIZES])]
    table["hint"] = table["hint"].astype(float).round(1)
    table = table.drop_duplicates(subset=["stage", "size", "method", "hint", "problem_id"], keep="last")
    table["rate"] = table["passed"].str.strip().map(lambda bits: bits.count("1") / len(bits))
    return table


def curve(table: pd.DataFrame, stage: str, size: str, method: str) -> pd.DataFrame:
    rows = table[(table["stage"] == stage) & (table["size"] == size) & table["method"].isin(["none", method])]
    cells = rows.groupby("hint")["rate"].agg(["mean", "std", "count"]).reset_index()
    cells["half"] = 1.96 * cells["std"].fillna(0) / np.sqrt(cells["count"])
    return cells


def style(ax: plt.Axes) -> None:
    ax.set_xticks(np.round(np.arange(0, 1.01, 0.2), 1))
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def by_stage(table: pd.DataFrame, out: Path) -> Path:
    colors = plt.cm.viridis(np.linspace(0.08, 0.82, len(SIZES)))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharey="row", sharex=True)
    for row, (method, method_title) in enumerate(METHODS):
        for col, (stage, stage_title, _, _) in enumerate(STAGES):
            ax = axes[row, col]
            for color, (size, label) in zip(colors, SIZES, strict=True):
                cells = curve(table, stage, size, method)
                ax.plot(cells["hint"], cells["mean"], "-o", color=color, ms=3.5, lw=1.8, label=label)
                ax.fill_between(cells["hint"], cells["mean"] - cells["half"], cells["mean"] + cells["half"], color=color, alpha=0.18, lw=0)
            for value, label, ls in TARGETS[stage]:
                ax.axhline(value, color="#1f1f1e", ls=ls, lw=1.2, label=label)
            ax.set_title(f"{stage_title} — {method_title.lower()}", fontsize=10, loc="left")
            style(ax)
            if row == 1:
                ax.set_xlabel("hint level H (0 = unhinted)")
            if row == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        axes[row, 0].set_ylabel(f"{method_title} accuracy (95% CI)")
    fig.suptitle(
        "Mix25 ladder on hinted OlympiadBench, by training stage (completion prompts, 655 problems); "
        "horizontal lines: Mochi's unhinted accuracy",
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path = out / "mix25_stages_hint_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def by_rung(table: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True)
    for row, (method, method_title) in enumerate(METHODS):
        for col, (size, label) in enumerate(SIZES):
            ax = axes[row, col]
            for stage, stage_title, _, _ in STAGES:
                color, ls = STAGE_STYLE[stage]
                cells = curve(table, stage, size, method)
                ax.plot(cells["hint"], cells["mean"], ls, marker="o", color=color, ms=3.5, lw=1.8, label=stage_title)
                ax.fill_between(cells["hint"], cells["mean"] - cells["half"], cells["mean"] + cells["half"], color=color, alpha=0.14, lw=0)
            ax.set_title(f"{label} — {method_title.lower()}", fontsize=10, loc="left")
            style(ax)
            if row == 1:
                ax.set_xlabel("hint level H (0 = unhinted)")
        axes[row, 0].set_ylabel(f"{method_title} accuracy (95% CI)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Mix25 rungs: base vs LCE vs SFT on hinted OlympiadBench (completion prompts, 655 problems)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path = out / "mix25_stages_by_rung.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    table = load()
    print(table.groupby(["stage", "size"]).size().to_string())
    print("wrote", by_stage(table, out))
    print("wrote", by_rung(table, out))


if __name__ == "__main__":
    main()
