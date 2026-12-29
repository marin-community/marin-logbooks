# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute the notebook's quality tables from ``evidence/``. Needs only numpy: ``python scripts/summarize.py``."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).parent.parent / "evidence"
RESAMPLES = 10_000


def rows(name: str) -> list[dict[str, str]]:
    with (EVIDENCE / name).open() as stream:
        return list(csv.DictReader(stream))


def interval(groups: list[np.ndarray]) -> str:
    """Mean over groups of the mean difference, with a 95% bootstrap interval over the items in each group."""
    rng = np.random.default_rng(0)
    draws = [group[rng.integers(0, len(group), (RESAMPLES, len(group)))].mean(1) for group in groups]
    low, high = np.quantile(np.mean(draws, 0), (0.025, 0.975))
    return f"{np.mean([group.mean() for group in groups]):+.4f} [{low:+.4f}, {high:+.4f}]"


def held_out() -> None:
    table = rows("held_out_loss.csv")
    models = list(table[0])[3:]
    loss = {model: np.array([float(row[model]) for row in table]) for model in models}
    print(f"Held-out loss, {len(table)} sequences")
    for model in models:
        by_category = defaultdict(list)
        for row, change in zip(table, loss[model] - loss["full"], strict=True):
            by_category[row["category"]].append(change)
        categories = {name: round(float(np.mean(values)), 3) for name, values in sorted(by_category.items())}
        print(f"  {model}: {loss[model].mean():.4f}, minus full {interval([loss[model] - loss['full']])} {categories}")
    for first, second in (
        ("total-288", "reap-288"),
        ("total-192", "reap-192"),
        ("total-304-without-layers-0-2", "total-288"),
        ("total-200-without-layers-0-2", "total-192"),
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
        for model in ("full", "total-288", "total-192"):
            values = [np.array([float(row[model]) for row in group]) for group in groups.values()]
            change = [np.array([float(row[model]) - float(row["full"]) for row in group]) for group in groups.values()]
            chosen = [row for row in scores if row["kind"] == kind and row["model"] == model]
            trials, length, timeouts = (
                sum(int(row[key]) for row in chosen) for key in ("scored_trials", "length_stops", "timeouts")
            )
            print(
                f"  {model}: item mean {np.mean([value.mean() for value in values]):.4f}, "
                f"benchmark-metric mean {np.mean([float(row['score']) for row in chosen]):.4f}, "
                f"minus full {interval(change)}, length stops {length}/{trials}, timeouts {timeouts}/{trials}"
            )


if __name__ == "__main__":
    held_out()
    tool_calls()
    mini_suite()
