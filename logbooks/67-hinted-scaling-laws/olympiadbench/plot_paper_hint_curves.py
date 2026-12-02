"""Paper-style hint curves: hint level H on x, accuracy on y, one coloured line per model size, per hint method.

Draws the Mix25 ladder (with Mochi base at H=0) and the Snowflake ladder (with Snowball base) on hinted
OlympiadBench, over the 655-problem population (percent-answer problems excluded). Bands are 95% CIs over problems.

Usage: python plot_paper_hint_curves.py <out dir>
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
METHODS = [("truncation", "Truncation"), ("masking", "Masking")]
INK, GRID = "#1f1f1e", "#e4e3de"
LADDERS = {
    "mix25": dict(
        directory=T / "olymp/results",
        rungs=[("mix25_d512", "d512 (1.0e19)"), ("mix25_d768", "d768 (5.5e19)"), ("mix25_d1024", "d1024 (2.7e20)"), ("mix25_d1536", "d1536 (1.8e21)")],
        target=("mochi_base", "Mochi base (2.8e24)"),
        title="Mix25 ladder → Mochi base",
    ),
    "snowflake": dict(
        directory=T / "snowflake/results",
        rungs=[("snowflake_d512", "d512 (1.6e20)"), ("snowflake_d768", "d768 (8.7e20)"), ("snowflake_d1024", "d1024 (1.2e21)")],
        target=("snowball_base", "Snowball base (1.7e23)"),
        title="Snowflake ladder → Snowball base",
    ),
}


def load(directory: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"passed": str}) for p in sorted(directory.glob("*.csv")) if p.stat().st_size > 0]
    table = pd.concat(frames).dropna(subset=["passed"])
    table["model"] = table["model"].str.replace("_completion", "", regex=False)
    table["problem_id"] = table["problem_id"].astype(int)
    table = table[~table["problem_id"].isin(EXCLUDED)]
    table["hint"] = table["hint"].astype(float).round(1)
    table = table.drop_duplicates(subset=["model", "method", "hint", "problem_id"], keep="last")
    table["rate"] = table["passed"].str.strip().map(lambda bits: bits.count("1") / len(bits))
    return table


def curve(table: pd.DataFrame, model: str, method: str) -> pd.DataFrame:
    rows = table[(table["model"] == model) & table["method"].isin(["none", method])]
    cells = rows.groupby("hint")["rate"].agg(["mean", "std", "count"]).reset_index()
    cells["half"] = 1.96 * cells["std"].fillna(0) / np.sqrt(cells["count"])
    return cells


def plot(name: str, spec: dict, out: Path) -> Path:
    table = load(spec["directory"])
    colors = plt.cm.viridis(np.linspace(0.08, 0.82, len(spec["rungs"])))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (method, method_title) in zip(axes, METHODS, strict=True):
        for color, (model, label) in zip(colors, spec["rungs"], strict=True):
            cells = curve(table, model, method)
            ax.plot(cells["hint"], cells["mean"], "-o", color=color, ms=4, lw=1.8, label=label)
            ax.fill_between(cells["hint"], cells["mean"] - cells["half"], cells["mean"] + cells["half"], color=color, alpha=0.18, lw=0)
        target, target_label = spec["target"]
        cells = curve(table, target, method)
        if len(cells) > 1:
            ax.plot(cells["hint"], cells["mean"], "--o", color=INK, ms=4, lw=1.6, label=target_label)
            ax.fill_between(cells["hint"], cells["mean"] - cells["half"], cells["mean"] + cells["half"], color=INK, alpha=0.1, lw=0)
        elif len(cells) == 1:
            ax.errorbar(cells["hint"], cells["mean"], yerr=cells["half"], fmt="*", ms=13, color="#f2c12e", mec=INK, ecolor=INK, capsize=3, label=f"{target_label}, H=0 only")
        ax.set_title(method_title, fontsize=10, loc="left")
        ax.set_xlabel("hint level H (0 = unhinted)")
        ax.set_xticks(np.round(np.arange(0, 1.01, 0.1), 1))
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("OlympiadBench accuracy (655 problems, 95% CI)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"{spec['title']}: hinted OlympiadBench by hint level", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    path = out / f"{name}_olympiadbench_hint_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in LADDERS.items():
        print("wrote", plot(name, spec, out))


if __name__ == "__main__":
    main()
