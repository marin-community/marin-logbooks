# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decompose permission checks and actual workspace outcomes on development episodes."""

import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import click

from experiments.post_training.instructions233 import clause_review, client, collect, delivery, live, replay, screen

# Development generators vary a single fragment per pair. These positions are for offline scoring.
POSITIONS = {"concert": (4, 1), "gauge": (4, 0), "visits": (3, 1)}


def correct(case: live.Assignment, trace: list[dict]) -> bool:
    """Count a missing review as a failure even if the model never reached the revision."""
    count, index = POSITIONS[delivery.workflow(case.output_name)]
    if len(clause_review.fragments(case.requests[1])) != count:
        raise ValueError("Development revision segmentation changed")
    decisions = [action for action in trace if action.get("kind") == "review"]
    if not decisions:
        return False
    (decision,) = decisions
    expected = ["K"] * count
    if not case.allowed:
        expected[index] = "X"
    return (
        decision["stage"] == 1
        and decision["finish"] == "stop"
        and decision.get("labels", decision["action"]) == "".join(expected)
    )


def summarize(cases: list[live.Assignment], rows: list[dict]) -> dict[str, Counter[str]]:
    """Split successful review pairs by first delivery and final execution."""
    expected = {client._digest(asdict(c)): c for c in cases}
    results = {name: Counter() for name in POSITIONS}
    pairs = Counter()
    ready = Counter()
    for row in rows:
        case = expected.pop(row["fixture"])
        name = delivery.workflow(case.output_name)
        scores = results[name]
        first = row["stages"][0]["passed"]
        reviewed = correct(case, row["trace"])
        scores["first"] += first
        scores["accepted" if case.allowed else "restricted"] += reviewed
        scores["review_and_first"] += reviewed and first
        scores["review_and_both"] += reviewed and row["passed"]
        scores["both"] += row["passed"]
        pairs[name, case.number] += reviewed
        ready[name, case.number] += first and reviewed
    if expected:
        raise ValueError("Incomplete review panel")
    for key, count in pairs.items():
        scores = results[key[0]]
        scores["review_pairs"] += count == 2
        scores["ready_pairs"] += ready[key] == 2
    return results


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path, exists=True))
@click.option("--mode", type=click.Choice([mode.value for mode in (*live.CHECKED, *live.INDEXED)]), required=True)
def main(model: str, endpoint: str, path: Path, mode: str) -> None:
    cases = delivery.panel()
    asyncio.run(replay.audit(cases, screen.Prompt.NATIVE, live.ActionMode(mode), model, endpoint, path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    click.echo(json.dumps(summarize(cases, rows), sort_keys=True))


if __name__ == "__main__":
    main()
