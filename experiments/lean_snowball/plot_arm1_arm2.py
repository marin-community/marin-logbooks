# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate the Arm 1 & Arm 2 vs. Snowball 09-21 base comparison figure."""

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
        "Arm 1: Goedel\n(multi-turn)",
        "Arm 2: Nemotron\n(single-shot)",
    ]
    colors_pass1 = ["#64748B", "#0F766E", "#D97706"]
    colors_pass8 = ["#CBD5E1", "#99F6E4", "#FDE68A"]
    edge_pass8 = ["#475569", "#0F766E", "#B45309"]

    # Data format per panel:
    # (mean, ci_low, ci_high) in percentage points
    panels = [
        {
            "title": "Part A: One-Reply  —  miniF2F (n = 244)",
            "subtitle": "32k cap  •  131k check: Base 18.1% (p@8 36.9%) vs. Arm 1 21.1% (p@8 36.9%)",
            "ylim": (0, 76),
            "floor": 25.0,
            "floor_tag": "~25% floor",
            "pass1": [
                (20.85, 17.16, 24.74),
                (21.57, 17.52, 25.72),
                (30.38, 26.02, 35.04),
            ],
            "pass8": [
                (41.80, 35.66, 47.95),
                (38.93, 32.79, 45.08),
                (54.10, 47.95, 60.25),
            ],
            "callout": ("Arm 2 vs. Base: +9.5 pp avg@8, +12.3 pp pass@8", "#B45309", "#FEF3C7", "left"),
        },
        {
            "title": "Part A: One-Reply  —  ProofNet-Verified (n = 365)",
            "subtitle": "32k cap  •  format-independent single-reply check",
            "ylim": (0, 22),
            "floor": 13.0,
            "floor_tag": "~13% floor",
            "pass1": [
                (1.58, 0.79, 2.50),
                (1.54, 0.68, 2.60),
                (4.66, 3.08, 6.37),
            ],
            "pass8": [
                (5.75, 3.56, 8.22),
                (4.66, 2.47, 6.85),
                (11.23, 7.95, 14.52),
            ],
            "callout": ("Arm 2 vs. Base: +3.1 pp (3.0×) avg@8, +5.5 pp pass@8", "#B45309", "#FEF3C7", "left"),
        },
        {
            "title": "Part B: Compiler-Interactive  —  miniF2F (n = 244)",
            "subtitle": "Lean v4.34.1 + Mathlib, mini-swe-agent, 32k cap (format matches Arm 1 traces)",
            "ylim": (0, 94),
            "floor": 25.0,
            "floor_tag": "~25% floor",
            "pass1": [
                (13.82, 10.90, 17.01),
                (48.77, 43.95, 53.89),
                (13.06, 10.19, 16.29),
            ],
            "pass8": [
                (29.51, 24.18, 35.25),
                (70.49, 64.75, 76.23),
                (28.69, 23.77, 34.43),
            ],
            "callout": ("Arm 1 vs. Base: +35.0 pp (3.5×) avg@8, +41.0 pp pass@8", "#0F766E", "#CCFBF1", "left"),
        },
        {
            "title": "Part B: Compiler-Interactive  —  ProofNet-Verified (n = 365)",
            "subtitle": "Lean v4.34.1 + Mathlib, mini-swe-agent, 32k cap (format matches Arm 1 traces)",
            "ylim": (0, 58),
            "floor": 13.0,
            "floor_tag": "~13% floor",
            "pass1": [
                (1.30, 0.65, 2.12),
                (21.96, 18.84, 25.55),
                (1.47, 0.82, 2.23),
            ],
            "pass8": [
                (4.38, 2.47, 6.85),
                (40.55, 35.89, 45.75),
                (5.75, 3.56, 8.22),
            ],
            "callout": ("Arm 1 vs. Base: +20.7 pp (17×) avg@8, +36.2 pp pass@8", "#0F766E", "#CCFBF1", "left"),
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    x = np.arange(len(models))
    width = 0.34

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
            x - width / 2 - 0.015,
            p1_vals,
            width=width,
            color=colors_pass1,
            edgecolor="#0F172A",
            linewidth=0.6,
            zorder=3,
        )
        ax.errorbar(
            x - width / 2 - 0.015,
            p1_vals,
            yerr=[p1_err_lo, p1_err_hi],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.25,
            capsize=3.5,
            capthick=1.25,
            zorder=4,
        )

        bars8 = ax.bar(
            x + width / 2 + 0.015,
            p8_vals,
            width=width,
            color=colors_pass8,
            edgecolor=edge_pass8,
            linewidth=1.1,
            hatch="///",
            zorder=3,
        )
        ax.errorbar(
            x + width / 2 + 0.015,
            p8_vals,
            yerr=[p8_err_lo, p8_err_hi],
            fmt="none",
            ecolor="#334155",
            elinewidth=1.1,
            capsize=3.5,
            capthick=1.1,
            zorder=4,
        )

        # Direct data labels cleanly above error bars
        ymax = panel["ylim"][1]
        y_pad = ymax * 0.02
        for bar, (_, _, hi), val in zip(bars1, panel["pass1"], p1_vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                hi + y_pad,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.6,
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
                fontsize=8.9,
                fontweight="medium",
                color="#334155",
                zorder=6,
            )

        # Fixed-tactic floor reference line + clean right-edge pill outside the bars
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

        # Highlight callout banner cleanly in the top strip
        badge_text, border_col, fill_col, align = panel["callout"]
        ax.text(
            0.025 if align == "left" else 0.975,
            0.955,
            badge_text,
            transform=ax.transAxes,
            ha=align,
            va="top",
            fontsize=8.9,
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

        # Two-tier title + subtitle cleanly above the axes box
        ax.text(
            0.0,
            1.085,
            panel["title"],
            transform=ax.transAxes,
            fontsize=11.6,
            fontweight="bold",
            color="#0F172A",
            ha="left",
            va="bottom",
        )
        ax.text(
            0.0,
            1.022,
            panel["subtitle"],
            transform=ax.transAxes,
            fontsize=8.2,
            color="#475569",
            ha="left",
            va="bottom",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9.8, fontweight="semibold")
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(*panel["ylim"])
        ax.set_ylabel("Solve Rate (%)", fontsize=10, fontweight="semibold", color="#334155")
        ax.tick_params(axis="y", labelsize=9)

    # Balanced 2-row x 3-column legend
    legend_handles = [
        Patch(facecolor="#475569", edgecolor="#0F172A", linewidth=0.7, label="Solid bar: avg8 pass@1 (mean of 8)"),
        Patch(facecolor="#64748B", edgecolor="#0F172A", linewidth=0.6, label="Base: Snowball 09-21 SFT"),
        Patch(
            facecolor="#E2E8F0",
            edgecolor="#334155",
            linewidth=1.0,
            hatch="///",
            label="Hatched bar: pass@8 (any of 8)",
        ),
        Patch(
            facecolor="#0F766E",
            edgecolor="#0F172A",
            linewidth=0.6,
            label="Arm 1: Goedel-Prover-V3 (502M/epoch × 7.26 ≈ 3.65B tok)",
        ),
        Line2D(
            [0],
            [0],
            color="#DC2626",
            linestyle="--",
            linewidth=1.5,
            label="Fixed-tactic floor (~25% miniF2F ref, ~13% ProofNet)",
        ),
        Patch(
            facecolor="#D97706",
            edgecolor="#0F172A",
            linewidth=0.6,
            label="Arm 2: Nemotron Lean (#11648, 502M/epoch × 7.26 ≈ 3.64B tok)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.9,
        handlelength=1.9,
        columnspacing=1.5,
    )

    fig.suptitle(
        "Lean on Snowball (7.26-Pass SFT): Regime-Specific Gains for Arm 1 vs. Arm 2",
        fontsize=15.0,
        fontweight="bold",
        y=0.978,
        color="#0F172A",
    )

    fig.text(
        0.5,
        0.014,
        "Same Snowball 09-21 SFT base, Phase 2b recipe (bf16, seq_len=262k, batch=64, 7.26 epochs, token_weighted_accumulation=False), "
        "max_tokens=32,768/turn (serving max_model_len=131,072), #12511 fixed Lean v4.34.1 kernel grader (0 grader failures).\n"
        "Error bars show 95% bootstrap CIs over problems. Part B uses identical mini-swe-agent harness across all models; "
        "Part A one-reply is shown alongside as the format-independent check. Arm 3 (combined) SFT in progress.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#475569",
        linespacing=1.45,
    )

    plt.subplots_adjust(left=0.055, right=0.935, top=0.815, bottom=0.105, wspace=0.29, hspace=0.38)

    out_path = Path("experiments/lean_snowball/figures/arm1_arm2_vs_base.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    print(f"Saved figure to {out_path.resolve()}")


if __name__ == "__main__":
    main()
