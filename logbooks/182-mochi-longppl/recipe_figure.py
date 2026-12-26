# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw matched recipe changes and the prospective D2048 comparison from --verify raw."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

ARMS = {"odds8": "8x sampling", "odds32": "32x sampling", "global15": "1.5x global LR", "global20": "2x global LR"}
BLUE = "#3358a6"
RUST = "#ac4821"
INK = "#172d44"


def draw(records: dict, dest: Path):
    """Use common loss units and separate sampling effects from rate changes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.65), gridspec_kw={"width_ratios": [0.92, 1.3]})
    fig.subplots_adjust(left=0.145, right=0.955, top=0.735, bottom=0.235, wspace=0.14)
    fig.text(
        0.04, 0.92, "Can the smaller models pick a 262K extension recipe?", fontsize=19, fontweight="bold", color=INK
    )
    fig.text(
        0.04,
        0.855,
        "Full loss on 771 matched tokens selected by Mochi or Qwen using the 4K suffix. Lower favors the alternative.",
        fontsize=11,
    )
    left, right = axes
    left.set_title("Measured effects by width", loc="left", fontweight="bold", color=INK, pad=14)
    right.set_title("Forecast vs. measured at D2048", loc="left", fontweight="bold", color=INK, pad=14)
    left.set_yticks(range(4), ARMS.values())
    right.set_yticks([])
    palette = ["#63768b", "#36236f", "#177468"]
    for ax in axes:
        ax.set_ylim(3.52, -0.52)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=INK, alpha=0.09)
        ax.axvline(0, color=INK, lw=1, alpha=0.6)
        for y in (0.5, 1.5, 2.5):
            ax.axhline(y, color=INK, lw=0.6, alpha=0.13)
    for j, arm in enumerate(ARMS):
        r = records[arm]
        for i, key in enumerate(("d768", "d1024", "d1536")):
            x = r[key]["value"] * 1000
            label = key.upper() if j == 0 else None
            left.scatter(
                x, j + (i - 1) * 0.195, marker=("o", "s", "^")[i], s=41, color=palette[i], label=label, zorder=3
            )
        for key, color, off, marker in (("prediction", BLUE, -0.135, "D"), ("actual", RUST, 0.135, "o")):
            v = r[key]
            y = j + off
            right.plot([v["low"] * 1000, v["high"] * 1000], [y, y], lw=1.6, color=color)
            label = ("Forecast" if key == "prediction" else "Measured") if j == 0 else None
            right.scatter(1000 * v["value"], y, s=45, color=color, marker=marker, label=label, zorder=3)
            right.text(
                49, y, f"{v['value']*1000:+.2f}", ha="right", va="center", color=color, fontweight="bold", fontsize=10
            )
    left.set_xlim(-34, 58)
    right.set_xlim(-34, 52)
    left.set_xticks([-20, 0, 20, 40])
    right.set_xticks([-20, 0, 20, 40])
    for ax in axes:
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, ncol=3, columnspacing=1, handletextpad=0.2
        )
    fig.text(
        0.04,
        0.068,
        "Change vs. 16x sampling in millinats per token at 7% of each budget. LR = learning rate.",
        fontsize=10,
    )
    fig.text(
        0.04,
        0.024,
        "95% document intervals exclude training variation and extrapolation error.",
        fontsize=10,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.results.read_text())
    if raw["condition"] != "4k" or raw["recipient"] != "raw" or raw["exclude_overlap"]:
        raise ValueError("Expected the full 4K single-save verification")
    draw(raw["results"]["equal_domain"]["metrics"]["union"], args.figure)


if __name__ == "__main__":
    main()
