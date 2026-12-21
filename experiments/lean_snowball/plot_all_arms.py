# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate the complete 4-arm (Base, Arm 1, Arm 2, Arm 3) Round 1 comparison figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#1E293B",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
        }
    )

    models = [
        "Base\n(09-21 SFT)",
        "Arm 1\nGoedel",
        "Arm 2\nNemotron",
        "Arm 3\nBoth",
    ]
    colors_pass1 = ["#64748B", "#0F766E", "#D97706", "#6D28D9"]
    colors_pass8 = ["#CBD5E1", "#99F6E4", "#FDE68A", "#DDD6FE"]
    edge_pass8 = ["#475569", "#0F766E", "#B45309", "#5B21B6"]

    # Data format per panel: (mean, ci_low, ci_high) in percentage points
    panels = [
        {
            "title": "Part A: One-Reply  —  miniF2F (n = 244)",
            "subtitle": "32k cap  •  Arm 3 beats Arm 2 by +5.4 pp avg@8 and Base by +15.0 pp",
            "ylim": (0, 82),
            "floor": 25.0,
            "floor_tag": "~25% floor",
            "pass1": [
                (20.85, 17.16, 24.74),
                (21.57, 17.52, 25.72),
                (30.38, 26.02, 35.04),
                (35.81, 30.99, 40.68),
            ],
            "pass8": [
                (41.80, 35.66, 47.95),
                (38.93, 32.79, 45.08),
                (54.10, 47.95, 60.25),
                (57.79, 51.64, 63.53),
            ],
            "callout": ("Arm 3 vs. Base: +15.0 pp avg@8 (+5.4 pp vs. Arm 2)", "#5B21B6", "#EDE9FE"),
        },
        {
            "title": "Part A: One-Reply  —  ProofNet-Verified (n = 365)",
            "subtitle": "32k cap  •  format-independent single-reply check",
            "ylim": (0, 23),
            "floor": 13.0,
            "floor_tag": "~13% floor",
            "pass1": [
                (1.58, 0.79, 2.50),
                (1.54, 0.68, 2.60),
                (4.66, 3.08, 6.37),
                (4.83, 3.25, 6.51),
            ],
            "pass8": [
                (5.75, 3.56, 8.22),
                (4.66, 2.47, 6.85),
                (11.23, 7.95, 14.52),
                (12.05, 8.77, 15.62),
            ],
            "callout": ("Arm 3 vs. Base: +3.3 pp (3.1×) avg@8, +6.3 pp pass@8", "#5B21B6", "#EDE9FE"),
        },
        {
            "title": "Part B: Compiler-Interactive  —  miniF2F (n = 244)",
            "subtitle": "Lean v4.34.1 + Mathlib, mini-swe-agent, 32k/turn (format matches Goedel traces)",
            "ylim": (0, 108),
            "floor": 25.0,
            "floor_tag": "~25% floor",
            "pass1": [
                (13.82, 10.90, 17.01),
                (48.77, 43.95, 53.89),
                (13.06, 10.19, 16.29),
                (62.91, 58.15, 67.78),
            ],
            "pass8": [
                (29.51, 24.18, 35.25),
                (70.49, 64.75, 76.23),
                (28.69, 23.77, 34.43),
                (82.38, 77.87, 86.48),
            ],
            "callout": ("Arm 3 vs. Base: +49.1 pp avg@8 (+14.1 pp vs. Arm 1)", "#5B21B6", "#EDE9FE"),
        },
        {
            "title": "Part B: Compiler-Interactive  —  ProofNet-Verified (n = 365)",
            "subtitle": "Lean v4.34.1 + Mathlib, mini-swe-agent, 32k/turn (format matches Goedel traces)",
            "ylim": (0, 74),
            "floor": 13.0,
            "floor_tag": "~13% floor",
            "pass1": [
                (1.30, 0.65, 2.12),
                (21.96, 18.84, 25.55),
                (1.47, 0.82, 2.23),
                (31.65, 27.98, 35.76),
            ],
            "pass8": [
                (4.38, 2.47, 6.85),
                (40.55, 35.89, 45.75),
                (5.75, 3.56, 8.22),
                (52.60, 47.67, 57.81),
            ],
            "callout": ("Arm 3 vs. Base: +30.4 pp (24×) avg@8 (+9.7 pp vs. Arm 1)", "#5B21B6", "#EDE9FE"),
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.5), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    x = np.arange(len(models))
    width = 0.36

    for ax, panel in zip(axes.flat, panels, strict=True):
        ax.set_facecolor("#F8FAFC")
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle="-", linewidth=0.7, color="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        p1_vals = [d[0] for d in panel["pass1"]]
        p1_err_lo = [d[0] - d[1] for d in panel["pass1"]]
        p1_err_hi = [d[2] - d[0] for d in panel["pass1"]]

        p8_vals = [d[0] for d in panel["pass8"]]
        p8_err_lo = [d[0] - d[1] for d in panel["pass8"]]
        p8_err_hi = [d[2] - d[0] for d in panel["pass8"]]

        bars1 = ax.bar(
            x - width / 2 - 0.012,
            p1_vals,
            width=width,
            color=colors_pass1,
            edgecolor="#0F172A",
            linewidth=0.6,
            zorder=3,
        )
        ax.errorbar(
            x - width / 2 - 0.012,
            p1_vals,
            yerr=[p1_err_lo, p1_err_hi],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.2,
            capsize=3.2,
            capthick=1.2,
            zorder=4,
        )

        bars8 = ax.bar(
            x + width / 2 + 0.012,
            p8_vals,
            width=width,
            color=colors_pass8,
            edgecolor=edge_pass8,
            linewidth=1.1,
            hatch="///",
            zorder=3,
        )
        ax.errorbar(
            x + width / 2 + 0.012,
            p8_vals,
            yerr=[p8_err_lo, p8_err_hi],
            fmt="none",
            ecolor="#334155",
            elinewidth=1.05,
            capsize=3.2,
            capthick=1.05,
            zorder=4,
        )

        ymax = panel["ylim"][1]
        y_pad = ymax * 0.018
        for bar, (_, _, hi), val in zip(bars1, panel["pass1"], p1_vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                hi + y_pad,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.1,
                fontweight="bold",
                color="#0F172A",
                zorder=6,
            )
        for bar, (_, _, hi), val in zip(bars8, panel["pass8"], p8_vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                hi + y_pad,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="medium",
                color="#334155",
                zorder=6,
            )

        floor_y = panel["floor"]
        ax.axhline(floor_y, color="#DC2626", linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)
        ax.annotate(
            panel["floor_tag"],
            xy=(1.0, floor_y),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            color="#B91C1C",
            fontsize=7.9,
            fontweight="semibold",
            ha="left",
            va="center",
            annotation_clip=False,
        )

        badge_text, border_col, fill_col = panel["callout"]
        ax.text(
            0.02,
            0.96,
            badge_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=border_col,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": fill_col,
                "edgecolor": border_col,
                "linewidth": 1.1,
            },
            zorder=5,
        )

        ax.text(
            0.0,
            1.082,
            panel["title"],
            transform=ax.transAxes,
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            ha="left",
            va="bottom",
        )
        ax.text(
            0.0,
            1.02,
            panel["subtitle"],
            transform=ax.transAxes,
            fontsize=8.2,
            color="#475569",
            ha="left",
            va="bottom",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9.6, fontweight="semibold")
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(*panel["ylim"])
        ax.set_ylabel("Solve Rate (%)", fontsize=10, fontweight="semibold", color="#334155")
        ax.tick_params(axis="y", labelsize=9)

    legend_handles = [
        Patch(facecolor="#475569", edgecolor="#0F172A", linewidth=0.7, label="Solid bar: avg8 pass@1 (mean of 8)"),
        Patch(facecolor="#64748B", edgecolor="#0F172A", linewidth=0.6, label="Base: Snowball 09-21 SFT"),
        Patch(
            facecolor="#D97706",
            edgecolor="#0F172A",
            linewidth=0.6,
            label="Arm 2: Nemotron (#11648, 502M/ep × 7.26 ≈ 3.64B)",
        ),
        Patch(
            facecolor="#E2E8F0",
            edgecolor="#334155",
            linewidth=1.0,
            hatch="///",
            label="Hatched bar: pass@8 (any of 8)",
        ),
        Patch(facecolor="#0F766E", edgecolor="#0F172A", linewidth=0.6, label="Arm 1: Goedel (502M/ep × 7.26 ≈ 3.65B)"),
        Patch(
            facecolor="#6D28D9",
            edgecolor="#0F172A",
            linewidth=0.6,
            label="Arm 3: Both combined (1.00B/ep × 7.26 ≈ 7.28B)",
        ),
        Line2D(
            [0],
            [0],
            color="#DC2626",
            linestyle="--",
            linewidth=1.5,
            label="Fixed-tactic floor (~25% miniF2F ref, ~13% ProofNet)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.938),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        handlelength=1.8,
        columnspacing=1.3,
    )

    fig.suptitle(
        "Lean on Snowball (Round 1, 7.26 Epochs): Super-Additive Synergy in Arm 3 Across All Benchmarks & Modes",
        fontsize=14.6,
        fontweight="bold",
        y=0.979,
        color="#0F172A",
    )

    fig.text(
        0.5,
        0.012,
        "Same Snowball 09-21 SFT base, Phase 2b recipe (bf16, seq_len=262k, batch=64, 7.26 epochs, token_weighted_accumulation=False), "
        "max_tokens=32,768/turn (serving max_model_len=131,072), #12511 fixed Lean v4.34.1 kernel grader.\n"
        "Error bars show 95% bootstrap CIs over problems. Part B uses identical mini-swe-agent harness across all models; "
        "Part A one-reply is shown alongside as the format-independent check.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#475569",
        linespacing=1.45,
    )

    plt.subplots_adjust(left=0.055, right=0.935, top=0.795, bottom=0.10, wspace=0.29, hspace=0.38)

    out_path = Path("experiments/lean_snowball/figures/all_arms_vs_base.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    print(f"Saved figure to {out_path.resolve()}")


if __name__ == "__main__":
    main()
