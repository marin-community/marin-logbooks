# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: E501, RUF001

"""Draw the figures in ``figures/`` from ``evidence/``. Needs numpy and matplotlib: ``python scripts/plot_figures.py``."""

import json
import re
from collections import Counter, defaultdict

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from summarize import EVIDENCE, RESAMPLES, rows, weighted_interval

FIGURES = EVIDENCE.parent / "figures"
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#8a8a8a"
CLEAR = dict(facecolor="white", edgecolor="none", pad=1.2)  # keeps gridlines out of text
REFERENCE = "mxfp8"  # the model that was pruned; every change is measured from it
MODELS = {
    "unquantized": ("Full, unquantized", "#4a4a4a"),
    "mxfp8": ("Full, MXFP8", "#257de0"),
    "h100-mxfp8": ("Full, MXFP8, on H100", "#8dbcf0"),
    "mxfp8-layers-0-2-empty": ("Full, MXFP8, layers 0–2 emptied", "#6a4ce2"),
    "reap-25-total": ("REAP 25%, total contribution", "#00966f"),
    "reap-25-average": ("REAP 25%, average contribution", "#7fd6bd"),
    "reap-50-total": ("REAP 50%, total contribution", "#e0591a"),
    "reap-50-average": ("REAP 50%, average contribution", "#f8b48f"),
}
WEIGHTS, CACHE = "#257de0", "#00b894"
REAP_TABLE = ("unquantized", "mxfp8", "reap-25-total", "reap-25-average", "reap-50-total", "reap-50-average")
MINUS = "\N{MINUS SIGN}"
NOT_RUN = {("agentic", "h100-mxfp8"), ("genomeqa-new", "h100-mxfp8")}
GROUPS = {
    "Science": {
        "gpqa-diamond": "GPQA Diamond",
        "supergpqa-2500": "SuperGPQA",
        "genomeqa": "GenomeQA",
        "frontierscience-olympiad": "FrontierScience Olympiad",
        "frontierscience-research": "FrontierScience Research",
        "physics-verified": "PHYSICS-Verified",
        "pdbthink": "PDBThink",
    },
    "Math & reasoning": {
        "imo-answerbench": "IMO-AnswerBench",
        "imo-proofbench": "IMO-ProofBench",
        "arc-agi-2": "ARC-AGI-2",
    },
    "Coding": {"livecodebench-sample": "LiveCodeBench sample"},
    "Knowledge & grounding": {"simpleqa-verified": "SimpleQA Verified", "facts-grounding-v2": "FACTS Grounding v2"},
    "Instructions & long context": {
        "ifbench": "IFBench",
        "multichallenge": "MultiChallenge",
        "longbench-v2": "LongBench v2",
        "mrcr": "MRCR",
    },
    "Agentic": {
        "swebench-multilingual": "SWE-bench Multilingual",
        "swebench-pro-hard": "SWE-bench Pro Hard",
        "swebench-science": "SWE-bench Science",
        "ds-1000": "DS-1000",
        "tb2": "Terminal-Bench 2",
        "ot-tblite": "OT-TBLite",
    },
}


def signed(value: float, digits: int = 1) -> str:
    text = f"{abs(value):.{digits}f}"
    return text if float(text) == 0 else ("+" if value > 0 else MINUS) + text


def spread(low: float, high: float, digits: int = 1) -> str:
    return f"({signed(low, digits)} to {signed(high, digits)})"


def bootstrap(groups: list[np.ndarray]) -> tuple[float, float, float]:
    """Mean over groups of the mean change, with a 95% interval that resamples the items in each group."""
    rng = np.random.default_rng(0)
    draws = [group[rng.integers(0, len(group), (RESAMPLES, len(group)))].mean(1) for group in groups]
    low, high = np.quantile(np.mean(draws, 0), (0.025, 0.975))
    return float(np.mean([group.mean() for group in groups])), float(low), float(high)


def canvas(width: float, height: float, title: str, subtitle: str) -> plt.Figure:
    figure = plt.figure(figsize=(width, height))
    figure.text(0.3 / width, 1 - 0.3 / height, title, size=17, weight="bold", va="top")
    figure.text(0.3 / width, 1 - 0.72 / height, subtitle, size=11.5, color=MUTED, va="top", linespacing=1.4)
    return figure


def panel(figure: plt.Figure, left: float, bottom: float, width: float, height: float) -> plt.Axes:
    """Axes placed in inches, with vertical gridlines only."""
    full_width, full_height = figure.get_size_inches()
    axes = figure.add_axes((left / full_width, bottom / full_height, width / full_width, height / full_height))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=MUTED, labelsize=11)
    axes.set_yticks([])
    axes.grid(axis="x", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    return axes


def mark(axes: plt.Axes, y: float, change: tuple[float, float, float], color: str, marker: str = "o") -> None:
    value, low, high = change
    axes.plot([low, high], [y, y], color=color, linewidth=2.6, solid_capstyle="round", zorder=3)
    ring = 0 if marker == "D" else 1.5
    axes.plot([value], [y], marker, markersize=8, color=color, markeredgecolor="white", markeredgewidth=ring, zorder=4)


def row_label(axes: plt.Axes, y: float, text: str, bold: bool = False) -> None:
    weight = "bold" if bold else "normal"
    axes.annotate(text, (0, y), (-10, 0), axes.get_yaxis_transform(), "offset points", ha="right", va="center",
                  size=12, weight=weight)  # fmt: skip


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / name, dpi=200, metadata={"Software": None})
    plt.close(figure)


def mini_values() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Item scores by kind, benchmark and model. The unquantized model is the mean of its repeats."""
    groups = defaultdict(list)
    for row in rows("mini_items.csv"):
        groups[row["kind"], row["benchmark"]].append(row)
    found = {"chat": {}, "agentic": {}}
    for (kind, name), group in groups.items():
        columns = {
            key: np.array([float(row[key]) for row in group]) for key in list(group[0])[3:] if all(r[key] for r in group)
        }
        repeats = [columns.pop(key) for key in list(columns) if key.startswith("unquantized-")]
        if repeats:
            columns["unquantized"] = np.mean(repeats, 0)
        found[kind][name] = columns
    return found


def change(values: list[dict[str, np.ndarray]], model: str) -> tuple[float, float, float]:
    return bootstrap([100 * (value[model] - value[REFERENCE]) for value in values])


def base(model: str) -> str:
    """Name of a model without its repeat number."""
    return re.sub(r"^unquantized-\d$", "unquantized", model)


def absent(axes: plt.Axes, y: float, kind: str, model: str) -> None:
    text = "Not run" if (kind, model) in NOT_RUN else "Running"
    axes.text(0.8, y, text, va="center", size=11, color=MUTED, style="italic", bbox=CLEAR)


def bar_note(axes: plt.Axes, x: float, y: float, value: str, detail: str) -> None:
    axes.text(x, y - (0.15 if detail else 0), value, va="center", weight="bold", size=12.5, bbox=CLEAR)
    axes.text(x, y + 0.2, detail, va="center", size=10, color=MUTED, bbox=CLEAR)


def overview() -> None:
    """Average scores and cut-off replies for each model."""
    values, scores = mini_values(), rows("mini_scores.csv")
    figure = canvas(
        15.8, 7.75, "Removing 25% of experts keeps the chat average within noise; removing 50% costs 11 to 14 points",
        "Mochi 535B on the marin-2026-11-30 mini suite, each benchmark weighted equally. Every REAP model is the MXFP8 model (8-bit experts) with\n"
        "that share of experts removed. Small text: change from Full, MXFP8 with its 95% interval. Unquantized chat is the mean of two runs.",
    )  # fmt: skip
    titles = {"chat": "Chat: average of 17 benchmarks", "agentic": "Agentic: average of 6 (98 trials)"}
    for column, kind in enumerate(("chat", "agentic")):
        axes = panel(figure, 3.8 + 4.15 * column, 0.85, 3.1, 5.35)
        axes.set_title(titles[kind], loc="left", size=12.5, weight="bold", pad=8)
        groups = list(values[kind].values())
        for y, (model, (label, color)) in enumerate(MODELS.items()):
            if column == 0:
                row_label(axes, y, label)
            if not all(model in group for group in groups):
                absent(axes, y, kind, model)
                continue
            mean = 100 * np.mean([group[model].mean() for group in groups])
            axes.barh(y, mean, 0.56, color=color)
            detail = ""
            if model != REFERENCE:
                value, low, high = change(groups, model)
                detail = f"{signed(value)} {spread(low, high)}"
            bar_note(axes, mean + 0.8, y, f"{mean:.1f}%", detail)
        axes.set(xlim=(0, 50), ylim=(len(MODELS) - 0.5, -0.5), xticks=range(0, 51, 10))
        axes.set_xlabel("Score, %", color=MUTED, size=11)
    axes = panel(figure, 12.25, 0.85, 3.1, 5.35)
    axes.set_title("Chat replies cut off at the token limit", loc="left", size=12.5, weight="bold", pad=8)
    for y, (model, (_, color)) in enumerate(MODELS.items()):
        chosen = [row for row in scores if base(row["model"]) == model and row["kind"] == "chat"]
        if not chosen:
            absent(axes, y, "chat", model)
            continue
        cut, trials = (sum(int(row[key]) for row in chosen) for key in ("length_stops", "scored_trials"))
        axes.barh(y, 100 * cut / trials, 0.56, color=color)
        bar_note(axes, 100 * cut / trials + 1, y, f"{100 * cut / trials:.0f}%", f"{cut} of {trials:,}")
    axes.set(xlim=(0, 70), ylim=(len(MODELS) - 0.5, -0.5), xticks=range(0, 71, 10))
    axes.set_xlabel("Share of replies, %", color=MUTED, size=11)
    save(figure, "1-benchmark-overview.png")


def benchmarks() -> None:
    """Change from the full MXFP8 model on each of the 23 benchmarks."""
    values = mini_values()
    members = {name: group for kind in values.values() for name, group in kind.items()}
    scores = {(row["benchmark"], row["model"]): row for row in rows("mini_scores.csv")}
    lines = []  # (y, kind of line, name, label)
    y = 0.0
    for group, names in GROUPS.items():
        lines.append((y, "group", "", group))
        for name, label in names.items():
            y += 1
            lines.append((y, "benchmark", name, label))
        y += 1
        if group in ("Instructions & long context", "Agentic"):
            y += 0.25
            kind = "agentic" if group == "Agentic" else "chat"
            lines.append((y, "average", kind, f"Average of the {len(values[kind])} {kind}"))
            y += 1.4
        else:
            y += 0.35
    height = 0.36 * y
    present = {model for group in members.values() for model in group}
    figure = canvas(
        16.4, height + 3.35, "REAP 50% loses points across chat; REAP 25% loses most on factual recall",
        "Change from Full, MXFP8 on each benchmark, paired by item, with 95% intervals. Rows have 6 to 100 trials, so single rows are noisy.\n"
        "SimpleQA and GenomeQA were rerun with more questions: see the factual recall figure. Dots weight items equally. The official ARC-AGI-2,\n"
        "GenomeQA and PDBThink scores do not, so their score columns can differ slightly from the dots.",
    )  # fmt: skip
    for column, level in enumerate(("reap-25", "reap-50")):
        axes = panel(figure, 3.0 + 4.05 * column, 1.35, 3.6, height)
        axes.axvline(0, color=INK, linewidth=1.4, zorder=2)
        axes.set_title(f"REAP {level[-2:]}% against Full, MXFP8", loc="left", size=13, weight="bold", pad=10)
        shown = [model for model in (f"{level}-total", f"{level}-average") if model in present]
        for y_line, kind, name, text in lines:
            chosen = {"benchmark": [members.get(name)], "average": list(values.get(name, {}).values())}.get(kind, [])
            for index, model in enumerate(shown):
                if chosen and all(model in group for group in chosen):
                    offset = (index - (len(shown) - 1) / 2) * 0.42
                    mark(
                        axes, y_line + offset, change(chosen, model), MODELS[model][1], "D" if kind == "average" else "o"
                    )
            if column == 0:
                row_label(axes, y_line, text, bold=kind != "benchmark")
        axes.set(xlim=(-85, 85), ylim=(y - 0.6, -0.7), xticks=range(-80, 81, 40))
        axes.set_xticklabels([signed(tick, 0) for tick in range(-80, 81, 40)])
        axes.set_xlabel("Change from Full, MXFP8, percentage points", color=MUTED, size=11)
    table = panel(figure, 11.05, 1.35, 5.1, height)
    table.grid(False)
    table.set(xlim=(0, 1), ylim=(y - 0.6, -0.7), xticks=[])
    heads = ("Unquan-\ntized", "MXFP8", "REAP 25%\ntotal", "REAP 25%\naverage", "REAP 50%\ntotal", "REAP 50%\naverage")
    columns = dict(zip(REAP_TABLE, np.linspace(0.1, 0.87, 6), strict=True))
    for x, head in zip(columns.values(), heads, strict=True):
        table.text(x, -0.75, head, ha="right", va="bottom", size=10, color=MUTED)
    table.text(1.0, -0.75, "Trials", ha="right", va="bottom", size=10, color=MUTED)
    table.text(0.0, -2.35, "Score, %", ha="left", size=12, weight="bold")
    for y_line, kind, name, _ in lines:
        if kind == "group":
            continue
        for model, x in columns.items():
            if kind == "benchmark":
                found = [float(row["score"]) for (b, m), row in scores.items() if b == name and base(m) == model]
            else:
                groups = list(values[name].values())
                found = [group[model].mean() for group in groups] if all(model in group for group in groups) else []
            text = f"{100 * np.mean(found):.1f}" if found else "\N{HORIZONTAL ELLIPSIS}"
            weight = "bold" if kind == "average" else "normal"
            table.text(x, y_line, text, ha="right", va="center", size=11.5, weight=weight)
        chosen = [r for (b, m), r in scores.items() if m == REFERENCE and (b == name or r["kind"] == name)]
        trials = sum(int(row["scored_trials"]) for row in chosen)
        table.text(1.0, y_line, str(trials), ha="right", va="center", size=11.5, color=MUTED)
    style = dict(marker="o", markersize=9, linewidth=2.6)
    figure.legend(
        handles=[Line2D([], [], color=c, label=label, **style) for m, (label, c) in MODELS.items() if m in present and "reap" in m]
        + [Line2D([], [], color=GRAY, label="Diamond: average, equal weights", **{**style, "marker": "D"})],
        loc="lower center", ncols=5, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.2 / figure.get_figheight()),
    )  # fmt: skip
    save(figure, "2-benchmark-changes.png")


def quantization() -> None:
    """Change from the unquantized model to the full MXFP8 model on each benchmark."""
    values, scores = mini_values(), {(row["benchmark"], row["model"]): row for row in rows("mini_scores.csv")}
    members = {name: group for kind in values.values() for name, group in kind.items() if "unquantized" in group}
    lines, y = [], 0.0
    for group, names in GROUPS.items():
        shown = {name: label for name, label in names.items() if name in members}
        if not shown:
            continue
        lines.append((y, "group", [], group))
        for name, label in shown.items():
            y += 1
            lines.append((y, name, [members[name]], label))
        y += 1.35
    for kind in ("chat", "agentic"):
        groups = [group for group in values[kind].values() if "unquantized" in group]
        if len(groups) == len(values[kind]):
            lines.append((y, "average", groups, f"Average of the {len(groups)} {kind}"))
            y += 1
    chat = [group for group in values["chat"].values()]
    value, low, high = (-x for x in change(chat, "unquantized"))
    height = 0.36 * y
    figure = canvas(
        12.6, height + 3.2, "8-bit experts show no clear loss against unquantized Mochi",
        f"Change from Full, unquantized (BF16) to Full, MXFP8, paired by item, with 95% intervals. Chat average: {signed(value)} points {spread(high, low)}.\n"
        "Unquantized chat scores come from two runs, and the dots use their mean. The gap between those runs shows how noisy single rows are.\n"
        "Dots weight items equally; official ARC-AGI-2, GenomeQA and PDBThink scores do not."
    )  # fmt: skip
    axes = panel(figure, 3.0, 0.95, 5.0, height)
    axes.axvline(0, color=INK, linewidth=1.4, zorder=2)
    table = panel(figure, 8.35, 0.95, 3.9, height)
    table.grid(False)
    columns = {"unquantized-1": 0.27, "unquantized-2": 0.52, "mxfp8": 0.77}
    for x, head in ((0.27, "Unquantized\nrun 1"), (0.52, "Unquantized\nrun 2"), (0.77, "MXFP8\n"), (1.0, "Trials\n")):
        table.text(x, -0.75, head, ha="right", va="bottom", size=10, color=MUTED)
    items = defaultdict(lambda: defaultdict(list))
    for row in rows("mini_items.csv"):
        for model in columns:
            if row[model]:
                items[row["kind"], model][row["benchmark"]].append(float(row[model]))
    any_clear = False
    for y_line, name, groups, label in lines:
        row_label(axes, y_line, label, bold=not groups or name == "average")
        if not groups:
            continue
        center, low, high = (-x for x in change(groups, "unquantized"))
        average = name == "average"
        clear = low < 0 or high > 0
        any_clear |= clear and not average
        mark(
            axes, y_line, (center, high, low), INK if average else "#257de0" if clear else GRAY, "D" if average else "o"
        )
        kind = "chat" if len(groups) == 17 else "agentic"
        for model, x in columns.items():
            if average:
                found = items[kind, model]
                text = f"{100 * np.mean([np.mean(v) for v in found.values()]):.1f}" if len(found) == len(groups) else "–"
            else:
                text = f"{100 * float(scores[name, model]['score']):.1f}" if (name, model) in scores else "–"
            table.text(x, y_line, text, ha="right", va="center", size=11.5, weight="bold" if average else "normal")
        chosen = [r for (b, m), r in scores.items() if m == REFERENCE and (r["kind"] == kind if average else b == name)]
        trials = sum(int(row["scored_trials"]) for row in chosen)
        table.text(1.0, y_line, str(trials), ha="right", va="center", size=11.5, color=MUTED)
    limits = (y - 0.4, -0.7)
    table.set(xlim=(0, 1), ylim=limits, xticks=[])
    axes.set(xlim=(-45, 65), ylim=limits, xticks=range(-40, 61, 20))
    axes.set_xticklabels([signed(tick, 0) for tick in range(-40, 61, 20)])
    note = ". Blue: interval excludes zero" if any_clear else ". Every benchmark's interval includes zero"
    axes.set_xlabel(f"MXFP8 minus unquantized, points{note}", color=MUTED, size=11)
    save(figure, "7-unquantized-or-mxfp8.png")


def usage() -> None:
    """Measured use and average contribution of one layer's experts, and which ones each ranking keeps."""
    layer = 32
    table = [row for row in rows("expert_usage.csv") if int(row["layer"]) == layer]
    use, average = (
        np.array([float(row[key]) for row in table]) for key in ("use_over_layer_average", "average_contribution")
    )
    average = average / average.mean()
    everything = defaultdict(list)
    for row in rows("expert_usage.csv"):
        everything[int(row["layer"])].append(float(row["use_over_layer_average"]))
    rankings = json.loads((EVIDENCE / "expert_rankings.json").read_text())
    figure = canvas(
        14.6, 6.6, "Average contribution drops busy experts; total contribution keeps them",
        f"Each dot is one of the 384 experts in layer {layer}, a typical layer, measured on 59.5 million calibration tokens. Both panels show REAP 50%.\n"
        "Total contribution is average contribution × how often the expert is used, so it keeps experts that do a little work very often.",
    )  # fmt: skip
    for column, (ranking, color) in enumerate((("average", "#e0591a"), ("total", "#257de0"))):
        kept = np.zeros(len(use), bool)
        kept[rankings[ranking][layer][:192]] = True
        axes = panel(figure, 0.95 + 4.75 * column, 0.95, 4.25, 3.95)
        axes.grid(axis="both", color=GRID, linewidth=1)
        axes.scatter(
            use[~kept], average[~kept], s=22, facecolors="white", edgecolors="#b0b0b0", linewidths=1.2, zorder=3
        )
        axes.scatter(use[kept], average[kept], s=24, color=color, edgecolors="white", linewidths=0.4, zorder=4)
        axes.set_title(f"Keep the highest {ranking} contribution", loc="left", size=12.5, weight="bold", pad=8)
        axes.set(xscale="log", yscale="log", xlim=(use.min() * 0.7, use.max() * 1.4))
        axes.set_ylim(np.quantile(average, 0.002) * 0.8, average.max() * 1.3)
        axes.xaxis.set_major_formatter(lambda value, _: f"{value:g}×")
        axes.set_yticks([0.3, 1, 3] if average.max() < 8 else [0.3, 1, 3, 10])
        axes.yaxis.set_major_formatter(lambda value, _: f"{value:g}×")
        axes.minorticks_off()
        axes.set_xlabel("How often it is used, against the layer average", color=MUTED, size=11)
        if column == 0:
            axes.set_ylabel("Average contribution per use, against the layer average", color=MUTED, size=11)
    bars = panel(figure, 11.0, 0.95, 2.9, 3.95)
    bars.set_title("Expert choices kept, all layers", loc="left", size=12.5, weight="bold", pad=8)
    lines = ((25, "average", 0.3), (25, "total", 1.1), (50, "average", 2.7), (50, "total", 3.5))
    for level, ranking, y in lines:
        keep = 384 * (100 - level) // 100
        share = np.mean(
            [np.array(everything[k])[rankings[ranking][k][:keep]].sum() / sum(everything[k]) for k in range(48)]
        )
        bars.barh(y, 100 * share, 0.62, color="#e0591a" if ranking == "average" else "#257de0")
        bars.text(2.5, y, ranking.capitalize(), va="center", color="white", size=11.5)
        bars.text(100 * share + 2, y, f"{100 * share:.1f}%", va="center", weight="bold", size=12.5, bbox=CLEAR)
    for y, level in ((-0.4, 25), (2.0, 50)):
        bars.text(0, y, f"REAP {level}%", va="center", weight="bold", size=11.5, bbox=CLEAR)
    bars.set(xlim=(0, 125), ylim=(4.1, -0.8), xticks=range(0, 101, 25))
    bars.set_xlabel("Share of the router's choices, %", color=MUTED, size=11)
    figure.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color="#e0591a", label="Kept by average contribution"),
            Line2D([], [], marker="o", linestyle="", color="#257de0", label="Kept by total contribution"),
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color="#b0b0b0", label="Removed"),
        ],
        loc="lower center", ncols=3, frameon=False, fontsize=11.5, bbox_to_anchor=(0.4, 0.05 / 6.6),
    )  # fmt: skip
    save(figure, "3-average-or-total.png")


def strategies() -> None:
    """Held-out loss for each way of choosing experts."""
    table = rows("held_out_loss.csv")
    full = np.array([float(row[REFERENCE]) for row in table])
    average, total, emptied = "#e0591a", "#257de0", "#6a4ce2"
    sections = {
        "REAP 25%": (
            ("reap-25-average", "Average contribution", average),
            ("reap-25-total", "Total contribution", total),
            ("reap-25-total-layers-0-2-empty", "Total contribution, layers 0–2 emptied", emptied),
        ),
        "REAP 50%": (
            ("reap-50-average", "Average contribution", average),
            ("reap-50-total", "Total contribution", total),
            ("reap-50-total-layers-0-2-empty", "Total contribution, layers 0–2 emptied", emptied),
        ),
        "No REAP, whole layers emptied": (
            ("mxfp8-layers-0-2-empty", "Layers 0–2 emptied", emptied),
            ("mxfp8-layers-0-11-empty", "Control: layers 0–11 emptied", GRAY),
        ),
    }
    figure = canvas(
        13.2, 7.0, "Ranking by total contribution and emptying layers 0–2 both reduce the loss",
        f"Rise in next-token loss over Full, MXFP8 ({full.mean():.3f}) on {len(table)} held-out conversations, with 95% intervals. Lower is better.\n"
        "With layers 0–2 emptied, REAP removes slightly fewer experts from the other layers, so the total removed stays about the same.",
    )  # fmt: skip
    axes = panel(figure, 4.95, 0.85, 5.6, 4.6)
    axes.axvline(0, color=INK, linewidth=1.4, zorder=2)
    y = 0.0
    for section, members in sections.items():
        row_label(axes, y, section, bold=True)
        for name, label, color in members:
            y += 1
            rise = bootstrap([np.array([float(row[name]) for row in table]) - full])
            mark(axes, y, rise, color)
            row_label(axes, y, label)
            axes.annotate(signed(rise[0], 3), (1, y), (14, 0), axes.get_yaxis_transform(), "offset points",
                          va="center", size=12, weight="bold")  # fmt: skip
            axes.annotate(spread(*rise[1:], 3), (1, y), (66, 0), axes.get_yaxis_transform(), "offset points",
                          va="center", size=11, color=MUTED)  # fmt: skip
        y += 1.35
    axes.set(xlim=(-0.01, 0.17), ylim=(y - 0.75, -0.6), xticks=np.arange(0, 0.161, 0.04))
    axes.set_xticklabels([f"{tick:.2f}" for tick in np.arange(0, 0.161, 0.04)])
    axes.set_xlabel("Rise in loss over Full, MXFP8, nats per token", color=MUTED, size=11)
    save(figure, "4-held-out-loss.png")


def compression() -> None:
    """Held-out loss against model size: one step of quantization, then REAP levels."""
    table = rows("held_out_loss.csv")
    size = {row["model"]: float(row["weights_gb"]) for row in rows("model_sizes.csv")}
    loss = {name: bootstrap([np.array([float(row[name]) for row in table])])[0] for name in size if name in table[0]}
    percent = {name: float(name.split("-")[1]) for name in loss if name.startswith("reap-")}
    figure = canvas(
        12.6, 7.4, "MXFP8 halves the model with almost no rise in loss; pruning raises it faster and faster",
        f"Mean next-token loss on {len(table)} held-out SFT conversations against the size of the model's weights. Lower is better.\n"
        "Every REAP model is also MXFP8. Its percentage is the share of routed experts removed.",
    )  # fmt: skip
    axes = panel(figure, 1.05, 0.95, 11.1, 5.2)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.yaxis.set_major_locator(mpl.ticker.AutoLocator())
    if "unquantized" in loss:
        pair = ("unquantized", REFERENCE)
        axes.plot([size[n] for n in pair], [loss[n] for n in pair], color=MODELS["unquantized"][1], linewidth=2.4)
    for kind, color in (("average", "#e0591a"), ("total", "#257de0")):
        names = [REFERENCE, *sorted((n for n in percent if n.endswith(kind)), key=percent.get)]
        axes.plot([size[n] for n in names], [loss[n] for n in names], color=color, linewidth=2.4, zorder=3)
        for name in names[1:]:
            axes.plot(
                size[name],
                loss[name],
                "o",
                markersize=9,
                color=color,
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=4,
            )
            above = kind == "average"
            axes.annotate(f"{percent[name]:g}%  {loss[name]:.3f}", (size[name], loss[name]), (-9, 7) if above else (9, -5),
                          textcoords="offset points", ha="right" if above else "left", va="bottom" if above else "top", size=11.5)  # fmt: skip
    for name in ("unquantized", REFERENCE):
        if name in loss:
            axes.plot(
                size[name],
                loss[name],
                "o",
                markersize=11,
                color=MODELS["unquantized"][1],
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=5,
            )
            axes.annotate(f"{MODELS[name][0]}\n{loss[name]:.3f}, {size[name]:,.0f} GB", (size[name], loss[name]), (0, -13),
                          textcoords="offset points", ha="center", va="top", size=12, weight="bold", bbox=CLEAR)  # fmt: skip
    low, high = min(loss.values()), max(loss.values())
    axes.set(xlim=(1130, min(size[n] for n in loss) - 95), ylim=(low - 0.17 * (high - low), high + 0.08 * (high - low)))
    axes.set_xlabel("Size of the weights, GB (smaller to the right)", color=MUTED, size=12)
    axes.set_ylabel("Held-out loss, nats per token", color=MUTED, size=12)
    handles = [
        Line2D([], [], color=MODELS["unquantized"][1], linewidth=2.4, label="Quantization: BF16 to MXFP8 experts"),
        Line2D([], [], color="#257de0", linewidth=2.4, marker="o", label="REAP by total contribution"),
        Line2D([], [], color="#e0591a", linewidth=2.4, marker="o", label="REAP by average contribution"),
    ]
    axes.legend(handles=handles, loc="upper left", facecolor="white", edgecolor="none", framealpha=1, fontsize=12)
    save(figure, "8-loss-by-model-size.png")


def factual_recall() -> None:
    """Outcomes of the larger SimpleQA and GenomeQA reruns."""
    table = rows("factual_recall_items.csv")
    outcomes = {
        "correct": ("Correct", "#008a17", "white"),
        "wrong": ("Wrong", "#ec4647", "white"),
        "declined": ("Declined or no answer", "#f2a600", INK),
        "cut off": ("Cut off at the token limit", "#a9a9a9", INK),
    }
    present = ("unquantized", REFERENCE, "h100-mxfp8", "mxfp8-layers-0-2-empty", "reap-25-total", "reap-25-average")
    figure = canvas(
        15.2, 10.2, "Only REAP loses factual recall: SimpleQA falls from 22.6% to 4.9% or 8.7% at REAP 25%",
        "What happened to each question. Same questions for every model, one run each. Changes are from Full, MXFP8. Of the 196 SimpleQA answers\n"
        "that REAP 25% by total contribution lost, 167 became wrong, 25 were declined and 4 were cut off. On GenomeQA, 46 of 49 were cut off.",
    )  # fmt: skip
    sections = (
        ("simpleqa-verified", "SimpleQA Verified, all 1,000 questions"),
        ("genomeqa-new", "GenomeQA, 300 new questions (65,536-token limit)"),
    )
    axes = panel(figure, 3.8, 1.3, 7.3, 7.3)
    for section, (benchmark, title) in enumerate(sections):
        chosen = [row for row in table if row["benchmark"] == benchmark]
        weight = np.array([float(row["weight"]) for row in chosen])
        base = np.array([row[REFERENCE] == "correct" for row in chosen], float)
        top = 7.1 * section
        axes.text(0, top - 0.75, title, size=12.5, weight="bold", va="center", bbox=CLEAR)
        for offset, model in enumerate(present):
            y, left = top + offset, 0.0
            row_label(axes, y, MODELS[model][0])
            if not chosen[0].get(model):
                absent(axes, y, benchmark, model)
                continue
            counts = Counter("declined" if row[model] == "no answer" else row[model] for row in chosen)
            for outcome, (_, color, ink) in outcomes.items():
                share = 100 * counts[outcome] / len(chosen)
                axes.barh(y, share, 0.7, left=left, color=color, edgecolor="white", linewidth=2)
                if share >= 4:
                    axes.text(left + share / 2, y, f"{share:.1f}%", ha="center", va="center", color=ink,
                              size=11.5 if share >= 6 else 9.5)  # fmt: skip
                left += share
            correct = np.array([row[model] == "correct" for row in chosen], float)
            score = 100 * np.average(correct, weights=weight)
            note, detail = f"{score:.1f}%", ""
            if model != REFERENCE:
                low, high = weighted_interval(correct - base, weight)
                detail = f"{signed(score - 100 * np.average(base, weights=weight))} {spread(100 * low, 100 * high)}"
            style = dict(xycoords=axes.get_yaxis_transform(), textcoords="offset points", va="center")
            axes.annotate(note, (1, y), (18, 0), size=13, weight="bold", **style)
            axes.annotate(detail, (1, y), (70, 0), size=11, color=MUTED, **style)
        heading = "Official score" if benchmark == "genomeqa-new" else "Score"
        axes.annotate(heading, (1, top - 0.75), (18, 0), axes.get_yaxis_transform(), "offset points", size=11,
                      color=MUTED, va="center")  # fmt: skip
    axes.set(xlim=(0, 100), ylim=(12.6, -1.05), xticks=range(0, 101, 20))
    axes.set_xlabel(
        "Share of questions, %. GenomeQA's official score weights question types equally, so it differs from the bar.",
        color=MUTED, size=11, loc="left",
    )  # fmt: skip
    figure.legend(
        handles=[Patch(color=color, label=label) for label, color, _ in outcomes.values()],
        loc="lower center", ncols=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.15 / 10.2),
    )  # fmt: skip
    save(figure, "5-factual-recall.png")


def memory() -> None:
    """Weights and context space per H100."""
    table = {row["layout"]: row for row in rows("h100_memory.csv")}
    layouts = (
        ("mxfp8", "Full, MXFP8\n2 nodes, 16 GPUs"),
        ("reap-50", "REAP 50%\n1 node, 8 GPUs"),
        ("reap-50-layers-0-2-empty", "REAP 50%, layers 0–2 emptied\n1 node, 8 GPUs"),
    )
    figure = canvas(
        13.4, 5.3, "REAP 50% fits on one 8× H100 node; full MXFP8 needs two; unquantized fits neither",
        "Memory per H100 as measured by vLLM with random weights in Mochi's shapes, 8-bit experts and CUDA graphs on. These runs did\n"
        "not use the real weights. Not shown: unquantized needs 85.6 GiB per GPU on 2 nodes, more than an H100 has. REAP 25% was not run; we\n"
        "estimate about 72 GiB per GPU on 1 node, which leaves almost no context space.",
    )  # fmt: skip
    axes = panel(figure, 3.25, 1.2, 5.9, 2.45)
    for y, (name, label) in enumerate(layouts):
        weights, cache = float(table[name]["weights_gib_per_gpu"]), float(table[name]["kv_gib_per_gpu"])
        row_label(axes, y, label)
        axes.barh(y, weights, 0.56, color=WEIGHTS, edgecolor="white", linewidth=2)
        axes.barh(y, cache, 0.56, left=weights, color=CACHE, edgecolor="white", linewidth=2)
        axes.text(weights / 2, y, f"{weights:.1f} GiB", ha="center", va="center", color="white", size=12, weight="bold")
        axes.text(weights + cache / 2, y, f"{cache:.1f}", ha="center", va="center", color=INK, size=12, weight="bold")
        context = int(table[name]["context_setting"])
        note, detail = {
            "mxfp8": (f"Started with a {context:,}-token context", "131,072 did not start at 0.90 memory use"),
            "reap-50": (f"Started with the full {context:,}-token context", f"{int(table[name]['kv_tokens_per_gpu']):,} tokens of space per GPU"),
            "reap-50-layers-0-2-empty": ("2.18 GiB less weight, 20% more context space", f"Tested with an {context:,}-token context only"),
        }[name]  # fmt: skip
        for shift, text, color in ((8, note, INK), (-8, detail, MUTED)):
            axes.annotate(
                text, (1, y), (14, shift), axes.get_yaxis_transform(), "offset points", va="center", size=11, color=color
            )
    axes.set(xlim=(0, 70), ylim=(2.5, -0.5), xticks=range(0, 71, 10))
    axes.set_xlabel("GiB per GPU", color=MUTED, size=11)
    figure.legend(
        handles=[Patch(color=WEIGHTS, label="Model weights"), Patch(color=CACHE, label="Context space (KV cache)")],
        loc="lower center", ncols=2, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.12 / 5.3),
    )  # fmt: skip
    save(figure, "6-h100-memory.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "text.color": INK})
    overview()
    benchmarks()
    usage()
    strategies()
    factual_recall()
    memory()
    quantization()
    compression()
