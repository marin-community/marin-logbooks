# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw the #125 notebook figures from ``forecast_tables.json`` (written by ``notebook_tables.py``)."""

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9a9a9a"
MUTED = "#b5b5ad"
FAMILY_COLOR = {"Muon-H banks": "#257de0", "Adam banks": "#f47230", "Other optimizer change": "#00b894"}
# A second channel beside colour: whether the recipe changes a learning-rate multiplier.
BASE_RATE_MARKER = "o"
CHANGED_RATE_MARKER = "^"
OTHER_MARKER = "D"
OTHER_RECIPES = {"S24", "S25", "S27"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXT,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def marker_for(record: dict) -> str:
    if record["recipe"] in OTHER_RECIPES:
        return OTHER_MARKER
    return BASE_RATE_MARKER if record.get("base_rate", True) else CHANGED_RATE_MARKER


def style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def title(fig, headline: str, subtitle: str, subtitle_y: float = 0.925) -> None:
    fig.text(0.012, 0.975, headline, fontsize=13, color=TEXT, ha="left", va="top")
    fig.text(0.012, subtitle_y, subtitle, fontsize=9.5, color=TEXT_SECONDARY, ha="left", va="top", linespacing=1.4)


def family_legend(fig, y: float) -> None:
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", markersize=8, markerfacecolor=color, markeredgecolor=SURFACE, label=name
        )
        for name, color in FAMILY_COLOR.items()
    ]
    handles += [
        Line2D(
            [],
            [],
            marker=BASE_RATE_MARKER,
            linestyle="",
            markersize=7,
            markerfacecolor=TEXT_SECONDARY,
            markeredgecolor=SURFACE,
            label="base learning rate",
        ),
        Line2D(
            [],
            [],
            marker=CHANGED_RATE_MARKER,
            linestyle="",
            markersize=8,
            markerfacecolor=TEXT_SECONDARY,
            markeredgecolor=SURFACE,
            label="changed multiplier",
        ),
        Line2D(
            [],
            [],
            marker=OTHER_MARKER,
            linestyle="",
            markersize=6.5,
            markerfacecolor=TEXT_SECONDARY,
            markeredgecolor=SURFACE,
            label="other change",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=SURFACE,
            markeredgecolor=TEXT_SECONDARY,
            markeredgewidth=1.6,
            label="set aside by the ladder",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, y),
        ncol=7,
        frameon=False,
        fontsize=8.6,
        handletextpad=0.2,
        columnspacing=1.1,
        labelcolor=TEXT_SECONDARY,
    )


def scatter_panel(
    ax,
    records: list[dict],
    measured_key: str,
    forecast_key: str,
    labels: dict[str, tuple[float, float, str]],
    lo: float = 0.45,
) -> None:
    hi = 1.1
    ax.plot([lo, hi], [lo, hi], color=REFERENCE, linewidth=1.0, zorder=1)
    for record in records:
        x, y = record.get(measured_key), record.get(forecast_key)
        if x is None or y is None:
            continue
        color = FAMILY_COLOR[record["family"]]
        if record["set_aside"]:
            ax.scatter(
                [x], [y], s=70, marker=marker_for(record), facecolor=SURFACE, edgecolor=color, linewidth=1.8, zorder=3
            )
        else:
            ax.scatter(
                [x], [y], s=78, marker=marker_for(record), facecolor=color, edgecolor=SURFACE, linewidth=1.4, zorder=3
            )
        if record["recipe"] in labels:
            dx, dy, align = labels[record["recipe"]]
            ax.annotate(
                record["recipe"],
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                color=TEXT_SECONDARY,
                ha=align,
                va="center",
            )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Snowball measured")
    style_axes(ax)


def same_count_figure(tables: dict, out: Path) -> None:
    records = tables["same_count"]["recipes"]
    summary = tables["same_count"]["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.73, bottom=0.11, wspace=0.07)
    title(
        fig,
        "Same-count pilots: mean absolute error 0.04 against Snowball, with nothing fitted on Snowball",
        "Loss after SFT / loss before, 21 Snowball recipes of 150 updates. Above the line = forecast too high.\n"
        "Forecast: power law in width over d512, d768 and d1024, read at 2560. One seed per rung.",
    )
    family_legend(fig, 0.855)
    scatter_panel(
        axes[0],
        records,
        "measured_all_sets",
        "forecast_all_sets",
        {
            "S27": (9, 0, "left"),
            "S23": (-9, 3, "right"),
            "S14": (6, 13, "left"),
            "S9": (-9, 3, "right"),
            "S24": (-9, -3, "right"),
            "S11": (9, -3, "left"),
            "S16": (0, 10, "center"),
        },
    )
    scatter_panel(
        axes[1],
        records,
        "measured_without_identity",
        "forecast_without_identity",
        {
            "S27": (9, 0, "left"),
            "S23": (9, 3, "left"),
            "S16": (9, -3, "left"),
        },
    )
    axes[0].set_ylabel("Ladder forecast at width 2560")
    axes[0].set_title("All SFT sets", loc="left", fontsize=10.5, color=TEXT)
    axes[1].set_title("Without identity-data (9 sources)", loc="left", fontsize=10.5, color=TEXT)
    for ax, key in ((axes[0], "all19"), (axes[1], "mac18")):
        s = summary[key]
        ax.text(
            0.035,
            0.965,
            f"{s['n']} recipes not set aside\nmean error {s['bias']:+.3f}\n"
            f"mean abs. error {s['mae']:.3f}\nguessing the average {s['null']:.3f}",
            transform=ax.transAxes,
            fontsize=8.8,
            color=TEXT,
            va="top",
            linespacing=1.45,
        )
    fig.savefig(out, dpi=200)
    plt.close(fig)


def exact_row_forecast_figure(tables: dict, out: Path) -> None:
    exact = tables["exact_row"]
    records = exact["recipes"]
    summary = exact["summary_by_set_aside"]["s27_aside"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.73, bottom=0.11, wspace=0.07)
    mae = summary["exact_row_all_sets"]["mae"]
    title(
        fig,
        f"Exact-row pilots: mean absolute error {mae:.2f} against Snowball, with nothing fitted on Snowball",
        "Loss after SFT / loss before, 21 Snowball recipes of 150 updates. Above the line = forecast too high.\n"
        "Each rung reads its Snowball pilot's own 4,800 rows. "
        "Forecast: power law in width over three rungs, read at 2560.",
    )
    family_legend(fig, 0.855)
    low = 0.35
    scatter_panel(
        axes[0],
        records,
        "measured_all_sets",
        "forecast_all_sets",
        {"S27": (9, 0, "left"), "S23": (9, 0, "left"), "S10": (-9, 4, "right"), "S14": (0, 10, "center")},
        lo=low,
    )
    scatter_panel(
        axes[1],
        records,
        "measured_without_identity",
        "forecast_without_identity",
        {"S27": (-9, 0, "right"), "S23": (9, 0, "left"), "S16": (9, -3, "left")},
        lo=low,
    )
    axes[0].set_ylabel("Ladder forecast at width 2560")
    axes[0].set_title("All SFT sets", loc="left", fontsize=10.5, color=TEXT)
    axes[1].set_title("Without identity-data (9 sources)", loc="left", fontsize=10.5, color=TEXT)
    for ax, key in ((axes[0], "exact_row_all_sets"), (axes[1], "exact_row_without_identity")):
        s = summary[key]
        ax.text(
            0.035,
            0.965,
            f"{s['n']} recipes not set aside\nmean error {s['bias']:+.3f}\n"
            f"mean abs. error {s['mae']:.3f}\nguessing the average {s['null']:.3f}",
            transform=ax.transAxes,
            fontsize=8.8,
            color=TEXT,
            va="top",
            linespacing=1.45,
        )
    fig.savefig(out, dpi=200)
    plt.close(fig)


def identity_rows_figure(tables: dict, out: Path) -> None:
    rows = tables["snowball_identity_rows"]
    replay = {r["recipe"]: r["replay_share"] for r in tables["same_count"]["recipes"]}
    groups = {
        "Muon-H banks, 1x": ("Muon-H banks at 1x (S1 to S5)", FAMILY_COLOR["Muon-H banks"], -0.14),
        "Adam banks": ("Adam banks (S9 to S11)", FAMILY_COLOR["Adam banks"], 0.14),
    }
    fig, ax = plt.subplots(figsize=(8.6, 5.7))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.75, bottom=0.12)
    title(
        fig,
        "At Snowball, identity-data loss follows the rows a pilot happened to draw",
        "identity-data loss after a 150-update pilot / before. One point per Snowball pilot, 23 pilots.\n"
        "Labels give the recipe and its replay share. Pilots with the same number of rows end close together.",
    )
    # S27 stores its weights in BF16; it is drawn with the other recipes and labelled.
    other = [r for r in rows if r["group"] not in groups or r["recipe"] == "S27"]
    for index, r in enumerate(other):
        x = r["identity_rows_drawn"] + (index % 5 - 2) * 0.035
        ax.scatter(
            [x],
            [r["identity_loss_ratio"]],
            s=46,
            marker="o",
            facecolor=MUTED,
            edgecolor=SURFACE,
            linewidth=1.2,
            zorder=2,
        )
        if r["recipe"] == "S27":
            ax.annotate(
                "S27 (BF16 weights)",
                (x, r["identity_loss_ratio"]),
                xytext=(-9, 0),
                textcoords="offset points",
                fontsize=8.3,
                color=TEXT_SECONDARY,
                ha="right",
                va="center",
            )
    label_offsets = {
        ("S1", 0): (-9, 6, "right"),
        ("S1", 2): (-9, 0, "right"),
        ("S2", 0): (0, -12, "center"),
        ("S3", 0): (-9, 6, "right"),
        ("S4", 0): (9, -6, "left"),
        ("S5", 0): (-9, 0, "right"),
        ("S9", 0): (0, 11, "center"),
        ("S9", 2): (9, -4, "left"),
        ("S10", 0): (9, 0, "left"),
        ("S11", 0): (9, 0, "left"),
    }
    for group, (_, color, dx) in groups.items():
        members = [r for r in rows if r["group"] == group and r["recipe"] != "S27"]
        seen: dict[int, int] = {}
        for r in members:
            n = r["identity_rows_drawn"]
            x = n + dx + 0.05 * seen.get(n, 0)
            seen[n] = seen.get(n, 0) + 1
            ax.scatter(
                [x],
                [r["identity_loss_ratio"]],
                s=84,
                marker="o",
                facecolor=color,
                edgecolor=SURFACE,
                linewidth=1.4,
                zorder=3,
            )
            two_seeds = sum(1 for m in members if m["recipe"] == r["recipe"]) > 1
            name = f"{r['recipe']} seed {r['pilot_seed']}" if two_seeds else r["recipe"]
            text = f"{name} ({replay[r['recipe']]})"
            ox, oy, align = label_offsets[(r["recipe"], r["pilot_seed"])]
            ax.annotate(
                text,
                (x, r["identity_loss_ratio"]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=8.3,
                color=TEXT_SECONDARY,
                ha=align,
                va="center",
            )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", markersize=8, markerfacecolor=color, markeredgecolor=SURFACE, label=label
        )
        for label, color, _ in groups.values()
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=7,
            markerfacecolor=MUTED,
            markeredgecolor=SURFACE,
            label="Other recipes (S14 to S27, all at 20% replay)",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.855),
        ncol=3,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        labelcolor=TEXT_SECONDARY,
    )
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0.2, 0.72)
    ax.set_xticks([0, 1, 2, 3], ["none", "1 row", "2 rows", "3 rows"])
    ax.set_xlabel("identity-data rows among the pilot's 4,800 training rows")
    ax.set_ylabel("identity-data loss, after / before")
    style_axes(ax)
    ax.grid(axis="x", visible=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def row_count_figure(tables: dict, out: Path) -> None:
    rows = tables["row_count_ablation"]
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    fig.subplots_adjust(left=0.31, right=0.975, top=0.66, bottom=0.165)
    title(
        fig,
        "Same-count pilots: mean error +0.03 on four recipes, against +0.17 for short pilots",
        "All SFT sets, identity-data included. Ladder forecast at width 2560, nothing fitted on Snowball.",
        subtitle_y=0.885,
    )
    for index, r in enumerate(rows):
        y = len(rows) - 1 - index
        ax.plot(
            [min(r["measured"], r["same_count"]), max(r["short"], r["short_corrected"])],
            [y, y],
            color=MUTED,
            linewidth=1.5,
            zorder=1,
        )
        ax.scatter([r["short"]], [y], s=70, marker="o", facecolor=SURFACE, edgecolor=MUTED, linewidth=2, zorder=3)
        ax.scatter(
            [r["short_corrected"]],
            [y],
            s=74,
            marker="s",
            facecolor=FAMILY_COLOR["Adam banks"],
            edgecolor=SURFACE,
            linewidth=1.4,
            zorder=3,
        )
        ax.scatter(
            [r["same_count"]],
            [y],
            s=92,
            marker="o",
            facecolor=FAMILY_COLOR["Muon-H banks"],
            edgecolor=SURFACE,
            linewidth=1.4,
            zorder=4,
        )
        ax.scatter([r["measured"]], [y], s=92, marker="D", facecolor=TEXT, edgecolor=SURFACE, linewidth=1.4, zorder=5)
    ax.set_yticks(range(len(rows)), [f"{r['recipe']}, {r['name']}" for r in reversed(rows)])
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0.48, 1.0)
    ax.set_xlabel("Loss after SFT / loss before (lower is better)")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=SURFACE,
            markeredgecolor=MUTED,
            markeredgewidth=2,
            label="Short pilot, earlier rate",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=8,
            markerfacecolor=FAMILY_COLOR["Adam banks"],
            markeredgecolor=SURFACE,
            label="Short pilot, corrected rate",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=9,
            markerfacecolor=FAMILY_COLOR["Muon-H banks"],
            markeredgecolor=SURFACE,
            label="Same-count pilot",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="",
            markersize=8,
            markerfacecolor=TEXT,
            markeredgecolor=SURFACE,
            label="Snowball measured",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.805),
        ncol=4,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        labelcolor=TEXT_SECONDARY,
    )
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def exact_row_figure(tables: dict, out: Path) -> None:
    exact = tables["exact_row"]
    rows = [r for r in exact["recipe_seeds"] if not r["set_aside"] and r["measured_identity"] is not None]
    for r in rows:
        r["exact_error"] = r["forecast_identity"] - r["measured_identity"]
        r["same_count_error"] = r["same_count_forecast_identity"] - r["measured_identity"]
    rows.sort(key=lambda r: r["same_count_error"])
    two_seed = {r["recipe"] for r in rows if sum(1 for q in rows if q["recipe"] == r["recipe"]) > 1}
    fig, ax = plt.subplots(figsize=(8.4, 7.7))
    fig.subplots_adjust(left=0.16, right=0.975, top=0.835, bottom=0.085)
    status = "preliminary" if exact["runs_scored"] < exact["runs_planned"] else "final"
    two_rung_note = " * = two rungs so far." if any(r["rungs_scored"] < 3 for r in rows) else ""
    same_count_mae = exact["summary"]["ex_ident"]["mae"]
    exact_row_mae = exact["summary"]["sb_ident"]["mae"]
    scored = f"{exact['runs_scored']} of {exact['runs_planned']} runs scored"
    title(
        fig,
        "Reading the pilot's own rows cuts the identity-data error "
        f"from {same_count_mae:.2f} to {exact_row_mae:.2f} ({status})",
        f"identity-data forecast minus Snowball measured, one row per Snowball pilot. {scored}.\n"
        "The two errors in the title are mean absolute errors over recipes." + two_rung_note,
        subtitle_y=0.94,
    )
    for index, r in enumerate(rows):
        ax.plot([r["same_count_error"], r["exact_error"]], [index, index], color=MUTED, linewidth=1.5, zorder=1)
        ax.scatter(
            [r["same_count_error"]], [index], s=62, marker="o", facecolor=SURFACE, edgecolor=MUTED, linewidth=2, zorder=3
        )
        ax.scatter(
            [r["exact_error"]],
            [index],
            s=84,
            marker="o",
            facecolor=FAMILY_COLOR["Muon-H banks"],
            edgecolor=SURFACE,
            linewidth=1.4,
            zorder=4,
        )
    ax.axvline(0, color=REFERENCE, linewidth=1.0, zorder=0)
    labels = []
    for r in rows:
        text = f"{r['recipe']} seed {r['pilot_seed']}" if r["recipe"] in two_seed else r["recipe"]
        labels.append(text + (" *" if r["rungs_scored"] < 3 else ""))
    ax.set_yticks(range(len(rows)), labels)
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(-0.33, 0.33)
    ax.set_xlabel("identity-data loss ratio: forecast minus measured (right of zero = forecast too high)")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=SURFACE,
            markeredgecolor=MUTED,
            markeredgewidth=2,
            label="Same-count pilot (no identity-data rows)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=9,
            markerfacecolor=FAMILY_COLOR["Muon-H banks"],
            markeredgecolor=SURFACE,
            label="Exact-row pilot (the Snowball pilot's own rows)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.885),
        ncol=2,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        labelcolor=TEXT_SECONDARY,
    )
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def identical_update_figure(tables: dict, out: Path) -> None:
    rows = [r for r in tables["identical_update"] if not r["set_aside"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.3), sharey=True)
    fig.subplots_adjust(left=0.33, right=0.985, top=0.70, bottom=0.12, wspace=0.08)
    title(
        fig,
        "Snowball's own 32-row update removes the S23 miss; the other forecasts move by 0.05 or less",
        "Forecast minus Snowball measured, exact-row pilots, for the ten recipes not set aside. Three rungs each.\n"
        "S27 (BF16 weights) ends above its starting loss in both designs and is left out.",
        subtitle_y=0.915,
    )
    panels = (
        (axes[0], "error_all_sets_4_row_updates", "error_all_sets_32_row_update", "All SFT sets"),
        (
            axes[1],
            "error_without_identity_4_row_updates",
            "error_without_identity_32_row_update",
            "Without identity-data",
        ),
    )
    for ax, before_key, after_key, panel_title in panels:
        for index, r in enumerate(rows):
            y = len(rows) - 1 - index
            ax.plot([r[before_key], r[after_key]], [y, y], color=MUTED, linewidth=1.5, zorder=1)
            ax.scatter([r[before_key]], [y], s=62, marker="o", facecolor=SURFACE, edgecolor=MUTED, linewidth=2, zorder=3)
            ax.scatter(
                [r[after_key]],
                [y],
                s=84,
                marker="o",
                facecolor=FAMILY_COLOR["Muon-H banks"],
                edgecolor=SURFACE,
                linewidth=1.4,
                zorder=4,
            )
        ax.axvline(0, color=REFERENCE, linewidth=1.0, zorder=0)
        ax.set_xlim(-0.25, 0.13)
        ax.set_xticks([-0.2, -0.1, 0.0, 0.1])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel("forecast minus measured")
        ax.set_title(panel_title, loc="left", fontsize=10.5, color=TEXT)
        style_axes(ax)
        ax.grid(axis="y", visible=False)
    labels = [f"{r['recipe']}, {r['name']}, {r['replay_share']} replay" for r in reversed(rows)]
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].tick_params(axis="y", labelcolor=TEXT)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=SURFACE,
            markeredgecolor=MUTED,
            markeredgewidth=2,
            label="1,200 updates of 4 rows, learning rate / \u221a8",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=9,
            markerfacecolor=FAMILY_COLOR["Muon-H banks"],
            markeredgecolor=SURFACE,
            label="150 updates of 32 rows, Snowball's learning rate",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.835),
        ncol=2,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        labelcolor=TEXT_SECONDARY,
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)


MOCHI_FAMILY_COLOR = {
    "Muon-H banks": FAMILY_COLOR["Muon-H banks"],
    "Adam banks": FAMILY_COLOR["Adam banks"],
    "Larger share of the SFT budget": FAMILY_COLOR["Other optimizer change"],
}


def rank_correlation(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        for rank, index in enumerate(order):
            out[index] = float(rank)
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def mochi_figure(tables: dict, out: Path) -> None:
    rows = tables["mochi_short_pilots"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.1), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.11, wspace=0.07)
    title(
        fig,
        "Mochi: short pilots order the recipes, and the level is off",
        "Loss after SFT / loss before, nine Mochi recipes. Above the line = forecast too high.\n"
        "Mochiko forecast: power law in width over d512 to d1536, read at 6144. "
        "Three seeds per rung, nothing fitted on Mochi.",
    )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", markersize=8, markerfacecolor=color, markeredgecolor=SURFACE, label=name
        )
        for name, color in MOCHI_FAMILY_COLOR.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.855),
        ncol=3,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        labelcolor=TEXT_SECONDARY,
    )
    panels = (
        (
            axes[0],
            "measured_all_sets",
            "forecast_all_sets",
            "All SFT sets",
            {
                "M1": (9, -9, "left", "M1, full SFT"),
                "M9": (9, 0, "left", "M9"),
                "M5": (-9, 0, "right", "M5"),
                "M7": (-9, 0, "right", "M7"),
                "M3": (-11, 1, "right", "M2, M3, M4,\nM6, M8"),
            },
        ),
        (
            axes[1],
            "measured_without_identity",
            "forecast_without_identity",
            "Without identity-data (9 sources)",
            {"M5": (9, 0, "left", "M5"), "M7": (9, -8, "left", "M7"), "M2": (10, 3, "left", "M2, M3, M4, M8")},
        ),
    )
    lo, hi = 0.4, 0.9
    for ax, measured_key, forecast_key, panel_title, labels in panels:
        ax.plot([lo, hi], [lo, hi], color=REFERENCE, linewidth=1.0, zorder=1)
        shown = [r for r in rows if r[measured_key] is not None and r[forecast_key] is not None]
        for r in shown:
            ax.scatter(
                [r[measured_key]],
                [r[forecast_key]],
                s=84,
                marker="o",
                facecolor=MOCHI_FAMILY_COLOR[r["family"]],
                edgecolor=SURFACE,
                linewidth=1.4,
                zorder=3,
            )
            if r["recipe"] in labels:
                dx, dy, align, text = labels[r["recipe"]]
                ax.annotate(
                    text,
                    (r[measured_key], r[forecast_key]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.5,
                    color=TEXT_SECONDARY,
                    ha=align,
                    va="center",
                )
        errors = [r[forecast_key] - r[measured_key] for r in shown]
        rho = rank_correlation([r[forecast_key] for r in shown], [r[measured_key] for r in shown])
        ax.text(
            0.035,
            0.965,
            f"{len(shown)} recipes\nmean error {sum(errors) / len(errors):+.3f}\n"
            f"mean abs. error {sum(abs(e) for e in errors) / len(errors):.3f}\nrank correlation {rho:.2f}",
            transform=ax.transAxes,
            fontsize=8.8,
            color=TEXT,
            va="top",
            linespacing=1.45,
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Mochi measured")
        ax.set_title(panel_title, loc="left", fontsize=10.5, color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("Mochiko forecast at width 6144")
    fig.savefig(out, dpi=200)
    plt.close(fig)


MOCHI_RECIPE_COLOR = {"M5": FAMILY_COLOR["Muon-H banks"], "M2": FAMILY_COLOR["Adam banks"]}
MOCHI_WIDTH_TICKS = (512, 768, 1024, 1536, 6144)


def power_law(widths: list[int], ratios: list[float]):
    """Least-squares line of log ratio in log width, returned as a function of width."""
    xs, ys = [math.log(w) for w in widths], [math.log(r) for r in ratios]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
    return lambda width: math.exp(my + slope * (math.log(width) - mx))


def mochi_exact_row_fit_figure(tables: dict, out: Path) -> None:
    data = tables["mochi_exact_row"]
    widths, target = data["widths"], data["target_width"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.0), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.75, bottom=0.11, wspace=0.07)
    title(
        fig,
        "Mochi: all-set forecasts within 0.015 of measured; without identity-data 0.06 to 0.09 high",
        "Mochiko exact-row pilots at 262,144 tokens, one seed per rung. Power law in width over the four rungs,\n"
        "read at Mochi's width, 6144. Nothing fitted on Mochi.",
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=MOCHI_RECIPE_COLOR[r["recipe"]],
            markeredgecolor=SURFACE,
            label=f"{r['recipe']}, {r['name']}",
        )
        for r in data["recipes"]
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=7.5,
            markerfacecolor=TEXT_SECONDARY,
            markeredgecolor=SURFACE,
            label="rung",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="",
            markersize=7,
            markerfacecolor=TEXT_SECONDARY,
            markeredgecolor=SURFACE,
            label="Mochi measured",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=7.5,
            markerfacecolor=SURFACE,
            markeredgecolor=TEXT_SECONDARY,
            markeredgewidth=1.6,
            label="short-pilot forecast",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.86),
        ncol=5,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        columnspacing=1.4,
        labelcolor=TEXT_SECONDARY,
    )
    panels = (
        (axes[0], "all_sets", "short_pilot_forecast_all_sets", "All SFT sets"),
        (axes[1], "without_identity", "short_pilot_forecast_without_identity", "Without identity-data (9 sources)"),
    )
    grid = [widths[0] * (target / widths[0]) ** (i / 60) for i in range(61)]
    for ax, key, short_key, panel_title in panels:
        notes = []
        for r in data["recipes"]:
            color = MOCHI_RECIPE_COLOR[r["recipe"]]
            fit = r[key]
            line = power_law(widths, fit["rung_ratios"])
            ax.plot(grid, [line(w) for w in grid], color=color, linewidth=1.8, alpha=0.6, zorder=2)
            ax.scatter(widths, fit["rung_ratios"], s=70, facecolor=color, edgecolor=SURFACE, linewidth=1.3, zorder=4)
            ax.scatter([target], [fit["forecast"]], s=26, facecolor=color, edgecolor=SURFACE, linewidth=1.0, zorder=4)
            ax.scatter(
                [target * 0.9],
                [fit["measured"]],
                s=62,
                marker="D",
                facecolor=color,
                edgecolor=SURFACE,
                linewidth=1.2,
                zorder=5,
            )
            ax.scatter(
                [target * 1.11], [r[short_key]], s=58, facecolor=SURFACE, edgecolor=color, linewidth=1.7, zorder=3
            )
            notes.append(
                f"{r['recipe']}: forecast {fit['forecast']:.3f}, Mochi {fit['measured']:.3f},"
                f" short pilots {r[short_key]:.3f}"
            )
        ax.text(0.03, 0.035, "\n".join(notes), transform=ax.transAxes, fontsize=8.8, color=TEXT, linespacing=1.45)
        ax.set_xscale("log")
        ax.set_xlim(440, 7400)
        ax.set_ylim(0.4, 1.0)
        ax.set_xticks(MOCHI_WIDTH_TICKS)
        ax.set_xticklabels([str(w) for w in MOCHI_WIDTH_TICKS])
        ax.minorticks_off()
        ax.set_xlabel("hidden width (log scale)")
        ax.set_title(panel_title, loc="left", fontsize=10.5, color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("loss after SFT / loss before")
    fig.text(
        0.012,
        0.012,
        "At width 6144 the diamond sits left of the line's end and the hollow circle right of it so the marks stay"
        " apart.",
        fontsize=8.3,
        color=TEXT_SECONDARY,
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)


MOCHI_RATIO_TICKS = (0.2, 0.4, 0.6, 0.8, 1.0)
MOCHI_SET_LABELS = {
    "M5": {
        "finance": (9, 0, "left", "finance"),
        "identity-data": (0, -19, "center", "identity-data"),
        "pooled small sources": (8, 0, "left", "pooled"),
        "interactive agent": (-11, 0, "right", "interactive agent"),
    },
    "M2": {
        "finance": (9, 0, "left", "finance"),
        "identity-data": (15, 0, "left", "identity-data"),
        "pooled small sources": (8, 0, "left", "pooled"),
        "interactive agent": (0, -16, "center", "interactive agent"),
    },
}


def mochi_exact_row_sets_figure(tables: dict, out: Path) -> None:
    data = tables["mochi_exact_row"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.12, wspace=0.07)
    title(
        fig,
        "Set by set, the Mochi forecast misses from 0.17 low to 0.41 high, and the misses offset",
        "One dot per held-out set, from the four-rung fit of that set. Dot area: the set's share of Mochi's starting"
        " loss.\nAbove the line = forecast too high. Loss after SFT / loss before. One seed per rung.",
    )
    lo, hi = 0.1, 1.0
    for ax, r in zip(axes, data["recipes"], strict=True):
        color = MOCHI_RECIPE_COLOR[r["recipe"]]
        labels = MOCHI_SET_LABELS[r["recipe"]]
        ax.plot([lo, hi], [lo, hi], color=REFERENCE, linewidth=1.0, zorder=1)
        for row in sorted(r["per_set"], key=lambda row: -row["share_of_all_sets_start"]):
            ax.scatter(
                [row["measured"]],
                [row["forecast"]],
                s=1500 * row["share_of_all_sets_start"],
                facecolor=color,
                edgecolor=SURFACE,
                linewidth=1.3,
                alpha=0.85,
                zorder=3,
            )
            if row["set"] in labels:
                dx, dy, align, text = labels[row["set"]]
                ax.annotate(
                    text,
                    (row["measured"], row["forecast"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.5,
                    color=TEXT_SECONDARY,
                    ha=align,
                    va="center",
                )
        ax.text(
            0.035,
            0.965,
            f"All sets: forecast {r['all_sets']['forecast']:.3f}, Mochi {r['all_sets']['measured']:.3f}\n"
            f"Per set: mean abs. error {r['per_set_mean_abs_error']:.3f}",
            transform=ax.transAxes,
            fontsize=8.8,
            color=TEXT,
            va="top",
            linespacing=1.45,
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(MOCHI_RATIO_TICKS)
        ax.set_yticks(MOCHI_RATIO_TICKS)
        ax.set_aspect("equal")
        ax.set_xlabel("Mochi measured")
        ax.set_title(f"{r['recipe']}, {r['name']}", loc="left", fontsize=10.5, color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("Mochiko forecast at width 6144")
    fig.savefig(out, dpi=200)
    plt.close(fig)


MOCHI_OVERLAP_LABELS = {
    "M5": {
        "finance": (-9, 0, "right", "finance"),
        "interactive agent": (-9, 0, "right", "interactive agent"),
        "pooled small sources": (9, 0, "left", "pooled"),
        "identity-data": (9, -9, "left", "identity-data"),
    },
    "M2": {
        "finance": (-9, 0, "right", "finance"),
        "interactive agent": (-9, 0, "right", "interactive agent"),
        "pooled small sources": (9, 0, "left", "pooled"),
        "identity-data": (9, 0, "left", "identity-data"),
    },
}


def mochi_heldout_overlap_figure(tables: dict, out: Path) -> None:
    data = tables["mochi_exact_row"]
    overlap = {name: row["net"] for name, row in tables["verdict"]["overlap_net_of_padding"].items()}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.78, bottom=0.12, wspace=0.07)
    title(
        fig,
        "Where held-out text repeats training rows, the Mochi forecast reads too high",
        "One dot per held-out set. Across: share of the set's 64-token windows, padding removed, that also occur"
        " in 120 sampled\ntraining rows of the same source, from the pilot's 32,000. Up: forecast minus Mochi"
        " measured, loss after SFT / loss before.",
    )
    for ax, r in zip(axes, data["recipes"], strict=True):
        color = MOCHI_RECIPE_COLOR[r["recipe"]]
        labels = MOCHI_OVERLAP_LABELS[r["recipe"]]
        ax.axhline(0.0, color=REFERENCE, linewidth=1.0, zorder=1)
        for row in r["per_set"]:
            x, y = overlap[row["set"]], row["error"]
            ax.scatter([x], [y], s=70, facecolor=color, edgecolor=SURFACE, linewidth=1.3, alpha=0.9, zorder=3)
            if row["set"] in labels:
                dx, dy, align, text = labels[row["set"]]
                ax.annotate(
                    text,
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.5,
                    color=TEXT_SECONDARY,
                    ha=align,
                    va="center",
                )
        ax.set_xlim(-0.03, 0.7)
        ax.set_ylim(-0.25, 0.47)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6])
        ax.set_xticklabels(["0%", "20%", "40%", "60%"])
        ax.set_yticks([-0.2, 0.0, 0.2, 0.4])
        ax.set_xlabel("held-out 64-token windows found in training rows")
        ax.set_title(f"{r['recipe']}, {r['name']}", loc="left", fontsize=10.5, color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("forecast minus Mochi measured")
    fig.savefig(out, dpi=200)
    plt.close(fig)


SET_KIND_COLOR = {"repeat": FAMILY_COLOR["Adam banks"], "identity": FAMILY_COLOR["Muon-H banks"], "other": MUTED}
SET_KIND_NAME = {
    "repeat": "held-out text mostly repeats training rows",
    "identity": "identity-data",
    "other": "other sets",
}
REPEATING_SETS = ("finance", "interactive agent")


def set_kind(name: str) -> str:
    if name in REPEATING_SETS:
        return "repeat"
    return "identity" if name == "identity-data" else "other"


def variance_by_set_figure(tables: dict, out: Path) -> None:
    decomposition = tables["verdict"]["set_decomposition"]
    panels = (
        (
            "Snowball: 13 pilots, ten source sets",
            decomposition["Snowball, pilots with per-set scores (ten source sets, equal tokens)"],
        ),
        ("Mochi: six pilots, 11 sets", decomposition["Mochi, six pilots"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4))
    fig.subplots_adjust(left=0.15, right=0.975, top=0.76, bottom=0.1, wspace=0.62)
    title(
        fig,
        "Three held-out sets carry most of the difference between recipes",
        "Share of the recipe-to-recipe variance in the loss ratio that each held-out set carries: the set's share of"
        " the starting loss\ntimes the covariance of its loss ratio with the all-set ratio, over that ratio's"
        " variance.",
    )
    handles = [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=8,
            markerfacecolor=SET_KIND_COLOR[kind],
            markeredgecolor=SURFACE,
            label=name,
        )
        for kind, name in SET_KIND_NAME.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.87),
        ncol=3,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        labelcolor=TEXT_SECONDARY,
    )
    for ax, (panel_title, record) in zip(axes, panels, strict=True):
        shares = sorted(record["variance_share"].items(), key=lambda item: item[1])
        names = [name.replace("pooled small sources", "pooled set") for name, _ in shares]
        values = [max(value, 0.0) for _, value in shares]
        ax.barh(names, values, color=[SET_KIND_COLOR[set_kind(name)] for name, _ in shares], height=0.62)
        for index, value in enumerate(values):
            ax.text(value + 0.012, index, f"{value * 100:.0f}%", va="center", fontsize=8.8, color=TEXT)
        ax.set_xlim(0, 0.78)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6])
        ax.set_xticklabels(["0%", "20%", "40%", "60%"])
        ax.set_title(panel_title, loc="left", fontsize=10.5, color=TEXT)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


REPEAT_SET_COLOR = {
    "finance": FAMILY_COLOR["Adam banks"],
    "interactive agent": FAMILY_COLOR["Muon-H banks"],
    "math": FAMILY_COLOR["Other optimizer change"],
}


def heldout_repeat_growth_figure(tables: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    fig.subplots_adjust(left=0.11, right=0.8, top=0.78, bottom=0.13)
    title(
        fig,
        "Repeated held-out text: finance keeps growing, interactive agent stops at 63%",
        "Share of a held-out set's 64-token windows, padding removed, found in the first k sampled training rows\n"
        "of the same source. 120 rows sampled from the pilot's 32,000.",
        subtitle_y=0.915,
    )
    for record in tables["verdict"]["repeats"]:
        growth = record["share_of_windows_found_by_rows_net_of_padding"]
        xs = [int(k) for k in growth]
        ys = [growth[k] for k in growth]
        color = REPEAT_SET_COLOR[record["set"]]
        ax.plot(xs, ys, color=color, linewidth=2.0, marker="o", markersize=5.5, markeredgecolor=SURFACE)
        ax.annotate(
            f"{record['set']}\n{record['train_rows_in_pilot']:,} rows in the pilot",
            (xs[-1], ys[-1]),
            xytext=(9, 9 if record["set"] == "math" else 0),
            textcoords="offset points",
            fontsize=8.8,
            color=TEXT_SECONDARY,
            va="center",
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 120])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "120"])
    ax.minorticks_off()
    ax.set_ylim(0, 0.7)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_yticklabels(["0%", "20%", "40%", "60%"])
    ax.set_xlabel("training rows sampled (log scale)")
    ax.set_ylabel("held-out windows found")
    style_axes(ax)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(__file__).with_name("forecast_tables.json"))
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parents[1] / "figures")
    args = parser.parse_args()
    tables = json.loads(args.tables.read_text())
    args.out_dir.mkdir(exist_ok=True)
    same_count_figure(tables, args.out_dir / "same_count_forecast.png")
    identity_rows_figure(tables, args.out_dir / "snowball_identity_rows.png")
    row_count_figure(tables, args.out_dir / "row_count_ablation.png")
    exact_row_figure(tables, args.out_dir / "exact_row_identity.png")
    exact_row_forecast_figure(tables, args.out_dir / "exact_row_forecast.png")
    mochi_figure(tables, args.out_dir / "mochi_short_pilot_forecast.png")
    identical_update_figure(tables, args.out_dir / "identical_update.png")
    mochi_exact_row_fit_figure(tables, args.out_dir / "mochi_exact_row_fit.png")
    mochi_exact_row_sets_figure(tables, args.out_dir / "mochi_exact_row_sets.png")
    mochi_heldout_overlap_figure(tables, args.out_dir / "mochi_heldout_overlap.png")
    variance_by_set_figure(tables, args.out_dir / "verdict_variance_by_set.png")
    heldout_repeat_growth_figure(tables, args.out_dir / "heldout_repeat_growth.png")


if __name__ == "__main__":
    main()
