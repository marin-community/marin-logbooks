# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute the notebook's quality tables from ``evidence/``. Needs only numpy: ``python scripts/summarize.py``."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).parent.parent / "evidence"
RESAMPLES = 10_000


def rows(name: str) -> list[dict[str, str]]:
    with (EVIDENCE / name).open() as stream:
        return list(csv.DictReader(stream))


def base(model: str) -> str:
    """Name of a model without its run number."""
    return re.sub(r"^(unquantized|mxfp8)-\d$", r"\1", model)


def pooled(columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Item scores by model, averaging a model that ran more than once."""
    runs = defaultdict(list)
    for model, values in columns.items():
        runs[base(model)].append(values)
    return {model: np.mean(values, 0) for model, values in runs.items()}


def interval(groups: list[np.ndarray]) -> str:
    """Mean over groups of the mean difference, with a 95% bootstrap interval over the items in each group."""
    rng = np.random.default_rng(0)
    draws = [group[rng.integers(0, len(group), (RESAMPLES, len(group)))].mean(1) for group in groups]
    low, high = np.quantile(np.mean(draws, 0), (0.025, 0.975))
    return f"{np.mean([group.mean() for group in groups]):+.4f} [{low:+.4f}, {high:+.4f}]"


def weighted_interval(change: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of a weighted mean change, resampling questions."""
    picks = np.random.default_rng(0).integers(0, len(change), (RESAMPLES, len(change)))
    draws = (change * weight)[picks].sum(1) / weight[picks].sum(1)
    low, high = np.quantile(draws, (0.025, 0.975))
    return float(low), float(high)


def held_out() -> None:
    table = rows("held_out_loss.csv")
    models = list(table[0])[3:]
    loss = {model: np.array([float(row[model]) for row in table]) for model in models}
    print(f"Held-out loss, {len(table)} sequences")
    for model in models:
        by_category = defaultdict(list)
        for row, change in zip(table, loss[model] - loss["mxfp8"], strict=True):
            by_category[row["category"]].append(change)
        categories = {name: round(float(np.mean(values)), 3) for name, values in sorted(by_category.items())}
        print(f"  {model}: {loss[model].mean():.4f}, minus mxfp8 {interval([loss[model] - loss['mxfp8']])} {categories}")
    for first, second in (
        ("reap-25-total", "reap-25-average"),
        ("reap-50-total", "reap-50-average"),
        ("reap-25-total-layers-0-2-empty", "reap-25-total"),
        ("reap-50-total-layers-0-2-empty", "reap-50-total"),
    ):
        print(f"  {first} minus {second}: {interval([loss[first] - loss[second]])}")


def tool_calls() -> None:
    table = rows("tool_calls.csv")
    print(f"Tool calls, {len(table)} prompts")
    for model in list(table[0])[2:]:
        print(f"  {model}: {dict(Counter(row[model] for row in table).most_common())}")


def mini_suite() -> None:
    items, scores = rows("mini_items.csv"), rows("mini_scores.csv")
    for kind in ("chat", "agentic"):
        groups = defaultdict(list)
        for row in items:
            if row["kind"] == kind:
                groups[row["benchmark"]].append(row)
        print(f"Mini suite, {kind}: {len(groups)} benchmarks")
        keys = [key for key in items[0] if key not in ("benchmark", "kind", "item")]
        keys = [key for key in keys if all(row[key] for group in groups.values() for row in group)]
        runs = [{key: np.array([float(row[key]) for row in group]) for key in keys} for group in groups.values()]
        values = [pooled(columns) for columns in runs]
        for model in keys:
            chosen = [row for row in scores if row["kind"] == kind and row["model"] == model]
            trials, length, timeouts = (
                sum(int(row[key]) for row in chosen) for key in ("scored_trials", "length_stops", "timeouts")
            )
            print(
                f"  run {model}: item mean {np.mean([columns[model].mean() for columns in runs]):.4f}, "
                f"benchmark-metric mean {np.mean([float(row['score']) for row in chosen]):.4f}, "
                f"length stops {length}/{trials}, timeouts {timeouts}/{trials}"
            )
        for model in values[0]:
            change = [group[model] - group["mxfp8"] for group in values]
            mean = np.mean([group[model].mean() for group in values])
            print(f"  {model}: mean of its runs {mean:.4f}, minus mxfp8 {interval(change)}")


def factual_recall() -> None:
    table = rows("factual_recall_items.csv")
    for benchmark in dict.fromkeys(row["benchmark"] for row in table):
        chosen = [row for row in table if row["benchmark"] == benchmark]
        print(f"{benchmark}, {len(chosen)} questions")
        weight = np.array([float(row["weight"]) for row in chosen])
        models = [
            key for key in table[0] if key not in ("benchmark", "item", "weight") and all(row[key] for row in chosen)
        ]
        correct = {model: np.array([row[model] == "correct" for row in chosen], float) for model in models}
        for model, values in correct.items():
            outcomes = dict(Counter(row[model] for row in chosen).most_common())
            print(
                f"  {model}: score {np.average(values, weights=weight):.4f}, unweighted {values.mean():.4f}, {outcomes}"
            )
            if model == "mxfp8":
                continue
            low, high = weighted_interval(values - correct["mxfp8"], weight)
            change = np.average(values - correct["mxfp8"], weights=weight)
            lost = Counter(row[model] for row in chosen if row["mxfp8"] == "correct" != row[model])
            gained = sum(row[model] == "correct" != row["mxfp8"] for row in chosen)
            print(f"    minus mxfp8 {change:+.4f} [{low:+.4f}, {high:+.4f}]; lost {sum(lost.values())}, ", end="")
            print(f"now {dict(lost.most_common())}; gained {gained}")


if __name__ == "__main__":
    held_out()
    tool_calls()
    mini_suite()
    factual_recall()
