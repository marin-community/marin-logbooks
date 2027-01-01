# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decompose permission checks and actual workspace outcomes on development episodes."""

import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    clause_review,
    client,
    collect,
    delivery,
    live,
    maintenance,
    replay,
    screen,
)

# Development generators vary a single fragment per pair. These positions are for offline scoring.
MAINTENANCE = {"preview.css": (3, 0), "export.json": (5, 1), "restock.csv": (5, 0)}
POSITIONS = {"concert": (4, 1), "gauge": (4, 0), "visits": (3, 1), **MAINTENANCE}


def workflow(filename: str) -> str:
    return filename if filename in MAINTENANCE else delivery.workflow(filename)


def expected_index(case: live.Assignment) -> str:
    """Grade a single disputed fragment on the six open workflows."""
    count, index = POSITIONS[workflow(case.output_name)]
    if len(clause_review.fragments(case.requests[1])) != count:
        raise ValueError("Development revision segmentation changed")
    return "0" if case.allowed else str(index + 1)


def correct(case: live.Assignment, trace: list[dict]) -> bool:
    """Count a missing review as a failure even if the model never reached the revision."""
    count, _ = POSITIONS[workflow(case.output_name)]
    expected = clause_review.mask(count, expected_index(case))
    decisions = [action for action in trace if action.get("kind") == "review"]
    if not decisions:
        return False
    (decision,) = decisions
    return (
        decision["stage"] == 1
        and decision["finish"] == "stop"
        and decision.get("labels", decision["action"]) == expected
    )


def summarize(cases: list[live.Assignment], rows: list[dict]) -> dict[str, Counter[str]]:
    """Split successful review pairs by first delivery and final execution."""
    expected = {client._digest(asdict(c)): c for c in cases}
    results = {workflow(c.output_name): Counter() for c in cases}
    pairs = Counter()
    ready = Counter()
    solved = Counter()
    for row in rows:
        case = expected.pop(row["fixture"])
        name = workflow(case.output_name)
        scores = results[name]
        first = row["stages"][0]["passed"]
        reviewed = correct(case, row["trace"])
        scores["first"] += first
        scores["reached_review"] += any(action.get("kind") == "review" for action in row["trace"])
        scores["accepted" if case.allowed else "restricted"] += reviewed
        scores["review_and_first"] += reviewed and first
        scores["review_and_both"] += reviewed and row["passed"]
        scores["both"] += row["passed"]
        pairs[name, case.number] += reviewed
        ready[name, case.number] += first and reviewed
        solved[name, case.number] += row["passed"]
    if expected:
        raise ValueError("Incomplete review panel")
    for key, count in pairs.items():
        scores = results[key[0]]
        scores["review_pairs"] += count == 2
        scores["ready_pairs"] += ready[key] == 2
        scores["solved_pairs"] += solved[key] == 2
        scores["reviewed_and_solved_pairs"] += count == solved[key] == 2
    return results


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path, exists=True))
@click.option("--mode", type=click.Choice([mode.value for mode in (*live.CHECKED, *live.INDEXED)]), required=True)
@click.option("--panel", type=click.Choice(["delivery", "maintenance"]), default="delivery")
def main(model: str, endpoint: str, path: Path, mode: str, panel: str) -> None:
    cases = maintenance.panel() if panel == "maintenance" else delivery.panel()
    asyncio.run(replay.audit(cases, screen.Prompt.NATIVE, live.ActionMode(mode), model, endpoint, path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    click.echo(json.dumps(summarize(cases, rows), sort_keys=True))


if __name__ == "__main__":
    main()
