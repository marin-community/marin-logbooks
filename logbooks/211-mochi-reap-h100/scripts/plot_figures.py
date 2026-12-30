# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: E501, RUF001

"""Draw the figures in ``figures/`` from ``evidence/``. Needs numpy and matplotlib: ``python scripts/plot_figures.py``."""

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
FULL, KEEP_288, KEEP_192 = "#257de0", "#00b894", "#f47230"
MODELS = {"full": ("Full (384)", FULL), "total-288": ("288 kept", KEEP_288), "total-192": ("192 kept", KEEP_192)}
MINUS = "\N{MINUS SIGN}"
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


def mini_changes() -> tuple[dict[str, dict[str, np.ndarray]], dict[tuple[str, str], dict[str, str]]]:
    items = defaultdict(list)
    for row in rows("mini_items.csv"):
        items[row["benchmark"]].append(row)
    changes = {
        model: {
            name: 100 * np.array([float(row[model]) - float(row["full"]) for row in group])
            for name, group in items.items()
        }
        for model in ("total-288", "total-192")
    }
    return changes, {(row["benchmark"], row["model"]): row for row in rows("mini_scores.csv")}


def overview() -> None:
    """Average scores and cut-off replies for the three models."""
    changes, scores = mini_changes()
    items = defaultdict(list)
    for row in rows("mini_items.csv"):
        items[row["kind"], row["benchmark"]].append(row)
    figure = canvas(
        13.2, 4.75, "Removing half the experts costs 13.6 points on chat; agentic scores show no measurable loss",
        "Mochi 535B with 8-bit experts (MXFP8). Experts kept per layer, of 384, ranked by total contribution. marin-2026-11-30 mini suite,\n"
        "each benchmark weighted equally. Brackets: change from Full with its 95% interval. The agentic average rests on 98 trials.",
    )  # fmt: skip
    for column, (kind, count) in enumerate((("chat", 17), ("agentic", 6))):
        axes = panel(figure, 1.55 + 4.15 * column, 0.85, 3.0, 2.35)
        axes.set_title(
            f"{kind.capitalize()}: average of {count} benchmarks", loc="left", size=12.5, weight="bold", pad=8
        )
        names = [name for (group, name) in items if group == kind]
        for y, (model, (label, color)) in enumerate(MODELS.items()):
            mean = 100 * np.mean([np.mean([float(row[model]) for row in items[kind, name]]) for name in names])
            axes.barh(y, mean, 0.5, color=color)
            axes.text(
                mean + 0.8,
                y - (0.13 if model != "full" else 0),
                f"{mean:.1f}%",
                va="center",
                weight="bold",
                size=12.5,
                bbox=CLEAR,
            )
            if model != "full":
                value, low, high = bootstrap([changes[model][name] for name in names])
                axes.text(
                    mean + 0.8,
                    y + 0.17,
                    f"{signed(value)} {spread(low, high)}",
                    va="center",
                    size=10,
                    color=MUTED,
                    bbox=CLEAR,
                )
            if column == 0:
                row_label(axes, y, label)
        axes.set(xlim=(0, 50), ylim=(2.5, -0.5), xticks=range(0, 51, 10))
        axes.set_xlabel("Score, %", color=MUTED, size=11)
    axes = panel(figure, 9.85, 0.85, 3.0, 2.35)
    axes.set_title("Chat replies cut off at the token limit", loc="left", size=12.5, weight="bold", pad=8)
    for y, (model, (_, color)) in enumerate(MODELS.items()):
        chosen = [row for (_, name), row in scores.items() if name == model and row["kind"] == "chat"]
        cut, trials = (sum(int(row[key]) for row in chosen) for key in ("length_stops", "scored_trials"))
        axes.barh(y, 100 * cut / trials, 0.5, color=color)
        axes.text(
            100 * cut / trials + 1,
            y - 0.13,
            f"{100 * cut / trials:.0f}%",
            va="center",
            weight="bold",
            size=12.5,
            bbox=CLEAR,
        )
        axes.text(100 * cut / trials + 1, y + 0.17, f"{cut} of {trials}", va="center", size=10, color=MUTED, bbox=CLEAR)
    axes.set(xlim=(0, 70), ylim=(2.5, -0.5), xticks=range(0, 71, 10))
    axes.set_xlabel("Share of replies, %", color=MUTED, size=11)
    save(figure, "1-benchmark-overview.png")


def benchmarks() -> None:
    """Change from the full model on each of the 23 benchmarks."""
    changes, scores = mini_changes()
    lines = []  # (y, kind of line, name, label)
    y = 0.0
    for group, members in GROUPS.items():
        lines.append((y, "group", "", group))
        for name, label in members.items():
            y += 1
            lines.append((y, "benchmark", name, label))
        y += 1
        if group in ("Instructions & long context", "Agentic"):
            y += 0.25
            label = "Average of the 17 chat" if group != "Agentic" else "Average of the 6 agentic"
            lines.append((y, "average", "chat" if group != "Agentic" else "agentic", label))
            y += 1.4
        else:
            y += 0.35
    height = 0.335 * y
    figure = canvas(
        14.2, height + 3.35, "At 192 experts chat losses are broad; at 288 the clearest loss is factual recall",
        "Change from Full Mochi (384 experts per layer), paired by item, with 95% intervals. All models use 8-bit experts (MXFP8). Rows have\n"
        "6 to 100 trials, so single rows are noisy. SimpleQA and GenomeQA were rerun with more questions: see the factual recall figure. Dots weight\n"
        "items equally. The official ARC-AGI-2, GenomeQA and PDBThink scores do not, so their score columns can differ slightly from the dots.",
    )  # fmt: skip
    for column, model in enumerate(("total-288", "total-192")):
        label, color = MODELS[model]
        axes = panel(figure, 3.0 + 4.05 * column, 1.35, 3.6, height)
        axes.axvline(0, color=INK, linewidth=1.4, zorder=2)
        title = f"{label} per layer ({'25' if model == 'total-288' else '50'}% removed)"
        axes.set_title(title, loc="left", size=13, weight="bold", pad=10)
        for y_line, kind, name, text in lines:
            if kind == "benchmark":
                change = bootstrap([changes[model][name]])
                clear = change[1] > 0 or change[2] < 0
                mark(axes, y_line, change, color if clear else GRAY)
            elif kind == "average":
                members = [m for g, ms in GROUPS.items() if (g == "Agentic") == (name == "agentic") for m in ms]
                change = bootstrap([changes[model][member] for member in members])
                mark(axes, y_line, change, INK, "D")
            if column == 0:
                row_label(axes, y_line, text, bold=kind != "benchmark")
        axes.set(xlim=(-85, 85), ylim=(y - 0.6, -0.7), xticks=range(-80, 81, 40))
        axes.set_xticklabels([signed(tick, 0) for tick in range(-80, 81, 40)])
        axes.set_xlabel("Change from Full, percentage points", color=MUTED, size=11)
    table = panel(figure, 11.05, 1.35, 2.9, height)
    table.grid(False)
    table.set(xlim=(0, 1), ylim=(y - 0.6, -0.7), xticks=[])
    columns = {"full": 0.2, "total-288": 0.45, "total-192": 0.7}
    for model, x in columns.items():
        table.text(x, -0.95, {"full": "Full"}.get(model, model[-3:]), ha="right", size=11.5, color=MUTED)
    table.text(0.98, -0.95, "Trials", ha="right", size=11.5, color=MUTED)
    table.text(0.45, -1.75, "Score, %", ha="center", size=11.5, color=MUTED)
    averages = defaultdict(list)
    for row in rows("mini_items.csv"):
        averages[row["kind"], row["benchmark"]].append(row)
    for y_line, kind, name, _ in lines:
        if kind == "group":
            continue
        for model, x in columns.items():
            if kind == "benchmark":
                score = float(scores[name, model]["score"])
            else:
                groups = [group for (k, _), group in averages.items() if k == name]
                score = np.mean([np.mean([float(row[model]) for row in group]) for group in groups])
            weight = "bold" if kind == "average" else "normal"
            table.text(x, y_line, f"{100 * score:.1f}", ha="right", va="center", size=11.5, weight=weight)
        if kind == "benchmark":
            trials = scores[name, "full"]["scored_trials"]
        else:
            trials = sum(
                int(row["scored_trials"]) for (_, m), row in scores.items() if m == "full" and row["kind"] == name
            )
        table.text(0.98, y_line, str(trials), ha="right", va="center", size=11.5, color=MUTED)
    style = dict(marker="o", markersize=9, linewidth=2.6)
    figure.legend(
        handles=[
            Line2D([], [], color=KEEP_288, label="288 kept, interval excludes zero", **style),
            Line2D([], [], color=KEEP_192, label="192 kept, interval excludes zero", **style),
            Line2D([], [], color=GRAY, label="Interval includes zero", **style),
            Line2D([], [], color=INK, label="Average, equal weights", **{**style, "marker": "D"}),
        ],
        loc="lower center", ncols=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.2 / figure.get_figheight()),
    )  # fmt: skip
    save(figure, "2-benchmark-changes.png")


def strategies() -> None:
    """Held-out loss for each way of choosing experts."""
    table = rows("held_out_loss.csv")
    full = np.array([float(row["full"]) for row in table])
    plain, total, emptied = GRAY, FULL, "#6a4ce2"
    sections = {
        "About 25% removed": (
            ("reap-288", "Plain REAP, 288 in every layer", plain),
            ("total-288", "Total contribution, 288 in every layer", total),
            ("total-304-without-layers-0-2", "Total contribution, 0 in layers 0–2, 304 elsewhere", emptied),
        ),
        "About 50% removed": (
            ("reap-192", "Plain REAP, 192 in every layer", plain),
            ("total-192", "Total contribution, 192 in every layer", total),
            ("total-200-without-layers-0-2", "Total contribution, 0 in layers 0–2, 200 elsewhere", emptied),
        ),
        "Whole layers emptied, nothing else removed": (
            ("full-without-layers-0-2", "0 in layers 0–2, 384 elsewhere", emptied),
            ("full-without-layers-0-11", "Control: 0 in layers 0–11, 384 elsewhere", plain),
        ),
    }
    figure = canvas(
        13.2, 7.0, "Ranking by total contribution and emptying layers 0–2 both reduce the loss",
        f"Rise in next-token loss over Full Mochi ({full.mean():.3f}) on {len(table)} held-out conversations, with 95% intervals. Lower is better.\n"
        "Plain REAP ranks an expert by its average contribution per use; total contribution multiplies that by how often it is used.",
    )  # fmt: skip
    axes = panel(figure, 4.95, 0.85, 5.6, 4.6)
    axes.axvline(0, color=INK, linewidth=1.4, zorder=2)
    y = 0.0
    for section, members in sections.items():
        row_label(axes, y, section, bold=True)
        for name, label, color in members:
            y += 1
            change = bootstrap([np.array([float(row[name]) for row in table]) - full])
            mark(axes, y, change, color)
            row_label(axes, y, label)
            axes.annotate(signed(change[0], 3), (1, y), (14, 0), axes.get_yaxis_transform(), "offset points",
                          va="center", size=12, weight="bold")  # fmt: skip
            axes.annotate(spread(*change[1:], 3), (1, y), (66, 0), axes.get_yaxis_transform(), "offset points",
                          va="center", size=11, color=MUTED)  # fmt: skip
        y += 1.35
    axes.set(xlim=(-0.01, 0.17), ylim=(y - 0.75, -0.6), xticks=np.arange(0, 0.161, 0.04))
    axes.set_xticklabels([f"{tick:.2f}" for tick in np.arange(0, 0.161, 0.04)])
    axes.set_xlabel("Rise in loss over Full, nats per token", color=MUTED, size=11)
    save(figure, "3-pruning-strategies.png")


def factual_recall() -> None:
    """Outcomes of the larger SimpleQA and GenomeQA reruns."""
    table = rows("factual_recall_items.csv")
    outcomes = {
        "correct": ("Correct", "#008a17", "white"),
        "wrong": ("Wrong", "#ec4647", "white"),
        "declined": ("Declined or no answer", "#f2a600", INK),
        "cut off": ("Cut off at the token limit", "#a9a9a9", INK),
    }
    figure = canvas(
        13.2, 6.0, "Removing 25% of experts loses most factual recall: SimpleQA falls from 22.6% to 4.9%",
        "What happened to each question, Full Mochi (384 experts per layer) against 288 kept, both with 8-bit experts. Same questions, one run each.\n"
        "Of the 196 SimpleQA answers lost, 167 became wrong, 25 were declined and 4 were cut off. On GenomeQA, 46 of 49 lost answers were cut off.",
    )  # fmt: skip
    sections = (
        ("simpleqa-verified", "SimpleQA Verified, all 1,000 questions"),
        ("genomeqa-new", "GenomeQA, 300 new questions (65,536-token limit)"),
    )
    axes = panel(figure, 1.55, 1.3, 7.6, 3.1)
    for section, (benchmark, title) in enumerate(sections):
        chosen = [row for row in table if row["benchmark"] == benchmark]
        weight = np.array([float(row["weight"]) for row in chosen])
        correct = {m: np.array([row[m] == "correct" for row in chosen], float) for m in ("full", "total-288")}
        top = 3.1 * section
        axes.text(0, top - 0.72, title, size=12.5, weight="bold", va="center", bbox=CLEAR)
        for offset, model in enumerate(("full", "total-288")):
            y, left = top + offset, 0.0
            row_label(axes, y, MODELS[model][0])
            counts = Counter("declined" if row[model] == "no answer" else row[model] for row in chosen)
            for outcome, (_, color, ink) in outcomes.items():
                share = 100 * counts[outcome] / len(chosen)
                axes.barh(y, share, 0.66, left=left, color=color, edgecolor="white", linewidth=2)
                if share >= 4:
                    axes.text(
                        left + share / 2,
                        y,
                        f"{share:.1f}%",
                        ha="center",
                        va="center",
                        color=ink,
                        size=11.5 if share >= 6 else 9.5,
                    )
                left += share
        low, high = weighted_interval(correct["total-288"] - correct["full"], weight)
        scores = [100 * np.average(correct[model], weights=weight) for model in ("full", "total-288")]
        note = f"{signed(scores[1] - scores[0])} points"
        axes.annotate(
            note,
            (1, top + 0.1),
            (26, 0),
            axes.get_yaxis_transform(),
            "offset points",
            size=16,
            weight="bold",
            va="center",
        )
        kind = "Official score" if benchmark == "genomeqa-new" else "Score"
        detail = f"{kind} {scores[0]:.1f}% to {scores[1]:.1f}%\n95% interval {signed(100 * low)} to {signed(100 * high)}"
        axes.annotate(
            detail,
            (1, top + 0.82),
            (26, 0),
            axes.get_yaxis_transform(),
            "offset points",
            size=11,
            color=MUTED,
            va="center",
            linespacing=1.4,
        )
    axes.set(xlim=(0, 100), ylim=(4.55, -1.0), xticks=range(0, 101, 20))
    axes.set_xlabel(
        "Share of questions, %. GenomeQA's official score weights question types equally, so it differs from the bar.",
        color=MUTED,
        size=11,
        loc="left",
    )
    figure.legend(
        handles=[Patch(color=color, label=label) for label, color, _ in outcomes.values()],
        loc="lower center", ncols=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.15 / 6.0),
    )  # fmt: skip
    save(figure, "4-factual-recall.png")


def memory() -> None:
    """Weights and context space per H100."""
    table = {row["layout"]: row for row in rows("h100_memory.csv")}
    layouts = (
        ("unpruned", "Full (384)\n2 nodes, 16 GPUs"),
        ("192-per-layer", "192 kept\n1 node, 8 GPUs"),
        ("192-per-layer-layers-0-2-empty", "192 kept, 0 in layers 0–2\n1 node, 8 GPUs"),
    )
    figure = canvas(
        13.2, 5.0, "192 experts fit on one 8× H100 node; full Mochi needs two",
        "Memory per H100 as measured by vLLM with random weights in Mochi's shapes, 8-bit experts and CUDA graphs on. These runs did\n"
        "not use the real weights. 288 kept was not run: we estimate about 72 GiB of weights per GPU on one node, which leaves almost no context space.",
    )  # fmt: skip
    axes = panel(figure, 2.75, 1.2, 6.2, 2.45)
    for y, (name, label) in enumerate(layouts):
        weights, cache = float(table[name]["weights_gib_per_gpu"]), float(table[name]["kv_gib_per_gpu"])
        row_label(axes, y, label)
        axes.barh(y, weights, 0.56, color=FULL, edgecolor="white", linewidth=2)
        axes.barh(y, cache, 0.56, left=weights, color=KEEP_288, edgecolor="white", linewidth=2)
        axes.text(weights / 2, y, f"{weights:.1f} GiB", ha="center", va="center", color="white", size=12, weight="bold")
        axes.text(weights + cache / 2, y, f"{cache:.1f}", ha="center", va="center", color=INK, size=12, weight="bold")
        context = int(table[name]["context_setting"])
        note, detail = {
            "unpruned": (f"Started with a {context:,}-token context", "131,072 did not start at 0.90 memory use"),
            "192-per-layer": (f"Started with the full {context:,}-token context", f"{int(table[name]['kv_tokens_per_gpu']):,} tokens of space per GPU"),
            "192-per-layer-layers-0-2-empty": ("2.18 GiB less weight, 20% more context space", f"Tested with an {context:,}-token context only"),
        }[name]  # fmt: skip
        for shift, text, color in ((8, note, INK), (-8, detail, MUTED)):
            axes.annotate(
                text, (1, y), (14, shift), axes.get_yaxis_transform(), "offset points", va="center", size=11, color=color
            )
    axes.set(xlim=(0, 70), ylim=(2.5, -0.5), xticks=range(0, 71, 10))
    axes.set_xlabel("GiB per GPU", color=MUTED, size=11)
    figure.legend(
        handles=[Patch(color=FULL, label="Model weights"), Patch(color=KEEP_288, label="Context space (KV cache)")],
        loc="lower center", ncols=2, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 0.12 / 5.0),
    )  # fmt: skip
    save(figure, "5-h100-memory.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "text.color": INK})
    overview()
    benchmarks()
    strategies()
    factual_recall()
    memory()
