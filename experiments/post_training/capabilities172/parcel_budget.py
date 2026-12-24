# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare parcel tracking with the same total allowance for one or seven completions."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import mechanisms, parcel_tracking, progress, state_eval
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

_FULL = ("whole", "final")
_CONTRASTS = (
    ("whole_extended", "assembled"),
    ("whole_standard", "whole_extended"),
    ("final_standard", "final_extended"),
    ("whole_standard", "final_standard"),
    ("whole_extended", "final_extended"),
)


def panels(items: list[parcel_tracking.Inventory]) -> list[evaluation.Panel]:
    """Reuse the whole, supplied-answer and individual prompts without budget hints."""
    full = []
    single = []
    for item in items:
        for task in item.tasks():
            name = task.id.rsplit("/", 1)[-1]
            if name in _FULL:
                full.append(task)
            elif name.startswith("bin-"):
                single.append(task)
    plans = []
    for label, budget in (("standard", evaluation.LONG_BUDGET), ("extended", mechanisms.EXTENDED)):
        tasks = [replace(task, id=f"{task.id}_{label}") for task in full]
        plans.append(evaluation._panel(f"parcel_{label}", budget, tasks))
    plans.append(evaluation._panel("parcel_bins", evaluation.SHORT_BUDGET, single))
    return plans


def summarize(items: list[parcel_tracking.Inventory], rows: dict) -> dict:
    """Count incomplete inventories and keep the cost of every component call."""
    if rows.keys() != {t.id for plan in panels(items) for t in plan.tasks}:
        raise ValueError("Expected both limits and all bins for each inventory")
    groups = defaultdict(list)
    bins = defaultdict(list)
    for item in items:
        length = str(len(item.swaps))
        for view in _FULL:
            for label in ("standard", "extended"):
                name = f"{view}_{label}"
                row = rows[f"{item.key}/{name}"]
                groups[name].append(report._outcome(row, item.key, length, row["answer"].strip() == item.answer))
        for position, letter in enumerate(item.answer, 1):
            row = rows[f"{item.key}/bin-{position}"]
            bins[str(position)].append(report._outcome(row, item.key, length, row["answer"].strip() == letter))
    groups["assembled"] = progress.all_pass(bins)
    return {
        "scores": progress.describe_groups(groups),
        "bins": progress.counts([row for group in bins.values() for row in group]),
        "change": {f"{left}_to_{right}": progress.paired(groups[left], groups[right]) for left, right in _CONTRASTS},
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    items = parcel_tracking.inventories()
    rows = state_eval.collect_or_load(directory, panels(items), evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "parcel_budget.json").write_text(
            json.dumps(summarize(items, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
