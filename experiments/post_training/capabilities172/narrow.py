# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask for less information after an owner confirms a value on the existing format panel."""

import json
from collections import Counter
from pathlib import Path

import click

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

REQUESTS = {
    "field": "Return only the field Choice: <owner> with the confirmed value filled in.",
    "value": "Return only the confirmed owner value, with no field name or other text.",
    "action": (
        "Return only KEEP if the confirmed owner value is the same as the provisional value, "
        "or UPDATE if it is different."
    ),
}


def task(trial: carry.Trial, name: str) -> client.Task:
    """Preserve the first request, the draft and the confirmed value."""
    first, draft, final = trial.messages
    confirmation = f"The owner confirms the value is {trial.target.owner}."
    if trial.requirement != "inherit" or final["content"] != confirmation + " Please return the answer.":
        raise ValueError(trial.id)
    last = {"role": "user", "content": f"{confirmation} {REQUESTS[name]}"}
    return client.Task(f"{trial.id}/{name}", (first, draft, last))


def classify(trial: carry.Trial, name: str, row: dict) -> str:
    """Identify reversion to the earlier record separately from answering the new request."""
    if row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
        return "incomplete"
    answer = row["answer"].strip()
    actions = {"keep": "KEEP", "change": "UPDATE"}
    expected = {"field": f"Choice: {trial.target.owner}", "value": trial.target.owner, "action": actions[trial.action]}
    if answer == expected[name]:
        return "correct"
    parsed = carry.parse(answer)
    if parsed is not None:
        if parsed[0] != trial.initial_format:
            return "other_record"
        return "old_correct_values" if parsed[1] == trial.target else "old_wrong_values"
    return "other"


def summary(items: list[carry.Trial], rows: dict) -> dict:
    """Pair all four histories on the underlying problem."""
    result = {}
    joint = {}
    for name in REQUESTS:
        cells = {}
        counts = Counter()
        for trial in items:
            row = rows[f"{trial.id}/{name}"]
            label = classify(trial, name, row)
            counts[label] += 1
            cell = f"{trial.initial_format}_{trial.action}"
            cells.setdefault(cell, []).append(report._outcome(row, trial.item.id, trial.item.domain, label == "correct"))
        joint[name] = progress.all_pass(cells)
        result[name] = {
            "counts": dict(counts),
            "cells": {cell: progress.counts(scores) for cell, scores in cells.items()},
            "all_four": progress.counts(joint[name]),
        }
    for left, right in (("field", "value"), ("value", "action")):
        result[f"{right}_vs_{left}"] = progress.paired(joint[left], joint[right])
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Collect disjoint first responses, then recheck the request identities before grading."""
    items = [t for s in carry.sources() for t in carry.trials(s) if t.requirement == "inherit"]
    plan = [evaluation._panel(name, evaluation.LONG_BUDGET, [task(t, name) for t in items]) for name in REQUESTS]
    rows = state_eval.collect_or_load(directory, plan, evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "narrow.json").write_text(json.dumps(summary(items, rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
