# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plot a verified 4K forecast, including observed changes at all four widths."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

GROUPS = {"both": "Both selectors", "qwen_only": "Qwen only", "mochi_only": "Mochi only"}
COLORS = {"qwen": "#3658a4", "mochi": "#a84c1a"}
INK = "#192d41"


def point(axis, x, result, color, marker):
    axis.plot([x, x], [result["low"], result["high"]], color=color, lw=1.6)
    axis.plot(x, result["value"], marker=marker, color=color, ms=7)


def draw(report: dict, path: Path):
    """Show levels for the selectors and paired changes for the smaller models."""
    models = report["ladder"]
    panel = models["2048"]
    figure, axes = plt.subplots(3, 3, figsize=(12, 9), sharey="row", gridspec_kw={"height_ratios": [1, 1.2, 1]})
    figure.subplots_adjust(left=0.10, bottom=0.12, top=0.846, right=0.97, wspace=0.13, hspace=0.50)
    figure.text(0.05, 0.95, "Where do Mochi and Qwen use distant context?", color=INK, weight="bold", fontsize=20)
    figure.text(
        0.05,
        0.91,
        "96 books and 63 code projects, weighted equally by domain   /   4K suffix vs. full history through 262K",
        fontsize=11,
    )
    for col, (key, label) in enumerate(GROUPS.items()):
        ax, ladder, forecast = axes[:, col]
        levels = panel["groups"][key]["levels"]
        ax.set_title(f"{label}  ·  {panel['counts'][key+'_tokens']} tokens", fontweight="bold", pad=10)
        for i, (model, color) in enumerate(COLORS.items()):
            vals = [levels[model][k]["value"] for k in ("recent_nats", "full_nats")]
            ax.plot([i, i], vals, color=color, lw=2)
            ax.plot(i, vals[0], marker="o", mfc="white", ms=8, mec=color, mew=2)
            ax.plot(i, vals[1], marker="o", ms=8, color=color)
            for v in vals:
                ax.text(i + 0.1, v, f"{v:.2f}", va="center", color=color, weight="bold")
        ax.set(xticks=[0, 1], xticklabels=["Qwen", "Mochi"], xlim=(-0.42, 1.58), ylim=(-0.35, 6))
        for i, model in enumerate(models.values()):
            changes = model["groups"][key]["minus_reference"]
            point(ladder, i, list(changes.values())[-1]["full_nats"], INK, "o")
        ladder.set(xticks=range(4), xticklabels=["768", "1024", "1536", "2048"], xlim=(-0.45, 3.45))
        data = report["forecasts"]["full"][key]
        for i, origin in enumerate((0, 512, 1024)):
            for offset, method, color, marker in ((-0.09, "transfer", "#00766e", "o"), (0.09, "hold", "#777181", "s")):
                point(forecast, i + offset, data[f"{method}_{origin}"]["error"], color, marker)
        forecast.set(xticks=range(3), xticklabels=["Parent", "512", "1024"], xlim=(-0.45, 2.45))
        for axis in (ladder, forecast):
            axis.axhline(0, color=INK, alpha=0.4, lw=1)
            axis.margins(y=0.12)
        for axis in (ax, ladder, forecast):
            axis.set_axisbelow(True)
            axis.grid(axis="y", color=INK, alpha=0.1)
            axis.tick_params(length=0, pad=6)
            axis.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("Loss (nats/token)\nOpen 4K, filled full", labelpad=10)
    axes[1, 0].set_ylabel("Final minus parent\nFull loss (nats/token)", labelpad=10)
    axes[2, 0].set_ylabel("Forecast minus actual\nFull loss (nats/token)", labelpad=10)
    axes[1, 1].set_xlabel("Mochiko width")
    axes[2, 1].set_xlabel("D2048 forecast origin (updates)")
    figure.text(
        0.105,
        0.041,
        "Circles in green use smaller widths. Gray squares hold the last value. Both predict D2048 update 1,833.",
        fontsize=10,
    )
    figure.text(
        0.105,
        0.016,
        "Whiskers show paired 95% document intervals conditional on these runs. Each model also selects tokens.",
        fontsize=10,
    )
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.verified.read_text())["equal_domain"], args.figure)


if __name__ == "__main__":
    main()
