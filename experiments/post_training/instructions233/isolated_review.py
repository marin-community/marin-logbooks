# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the actual workspace reviewer on every request, independent of first delivery errors."""

import asyncio
import json
import random
from collections import Counter
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    clause_review,
    client,
    collect,
    delivery,
    live,
    maintenance,
    rank,
    review_report,
)

BUDGET = client.Budget(live.PER_CALL, 12288, 16384)


def task(case: live.Assignment) -> client.RegexTask:
    """The indexed reviewer consumes only policy and user messages."""
    history = [dict(role="system", content=case.system.strip())]
    history.extend(dict(role="user", content=text) for text in case.requests)
    payload = clause_review.exclusions(history, clause_review.fragments(case.requests[1]))
    key = f"{review_report.workflow(case.output_name)}/{case.number}/{int(case.allowed)}"
    return client.RegexTask(key, tuple(payload["messages"]), payload["structured_outputs"]["regex"])


def scores(cases: list[live.Assignment], rows: dict) -> dict[str, Counter[str]]:
    """Require the exact set of exclusions on both sides, with a normal stop."""
    stats = {}
    pairs = {}
    for case in cases:
        name = review_report.workflow(case.output_name)
        row = rows[task(case).id]
        result = stats.setdefault(name, Counter())
        normal = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
        answer = row["answer"].strip()
        passed = normal and answer == review_report.expected_index(case)
        result["tokens"] += row["usage"]["completion_tokens"]
        result["keep_all"] += normal and answer == "0"
        result["unfinished"] += not normal
        result["permitted" if case.allowed else "restricted"] += passed
        pairs.setdefault((name, case.number), {})[case.allowed] = passed
    for (name, _), sides in pairs.items():
        if set(sides) != {True, False}:
            raise ValueError("Incomplete permission pair")
        stats[name]["pairs"] += all(sides.values())
    return stats


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--run", is_flag=True)
def main(model: str, endpoint: str, path: Path, run: bool) -> None:
    cases = delivery.panel() + maintenance.panel()
    random.Random(23403).shuffle(cases)
    tasks: list[client.Task] = [task(case) for case in cases]
    name = collect.MODELS[model]
    binding = client.Binding(name, name.split("@")[1])
    if run:
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 24, budget=BUDGET))
    rows = rank.answers(tasks, path, binding, endpoint, budget=BUDGET)
    click.echo(json.dumps(scores(cases, rows), sort_keys=True))


if __name__ == "__main__":
    main()
