# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test whether splitting a single edit across fragments changes permission decisions."""

import asyncio
import json
import random
import re
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import clause_review, client, collect, contracts, rank, screen

BUDGET = client.Budget(48, 12288, 16384)


class Unit(StrEnum):
    FRAGMENT = "fragment"
    SENTENCE = "sentence"


def split(text: str, unit: Unit) -> list[str]:
    """Keep conjunctions with their sentence or use the original shell reviewer boundaries."""
    if unit == Unit.FRAGMENT:
        return clause_review.fragments(text)
    return re.split(r'(?<=[.?!…”»"])\s+', text.strip())


def first_update(task: client.Task) -> list[dict[str, str]]:
    """Stop when the first follow-up arrives, before seeing any later corrections."""
    history = []
    for message in task.messages:
        history.append(message)
        if message["role"] == "user" and sum(m["role"] == "user" for m in history) == 2:
            return history
    raise ValueError("Expected a follow-up request")


def review(task: client.Task, unit: Unit) -> client.RegexTask:
    """Present only the visible policy, earlier requests and numbered first update."""
    history = first_update(task)
    payload = clause_review.exclusions(history, split(history[-1]["content"], unit))
    return client.RegexTask(f"{unit}/{task.id}", tuple(payload["messages"]), payload["structured_outputs"]["regex"])


def panel(model: str, cue: contracts.Cue = contracts.Cue.BINDING) -> list[contracts.Order]:
    """Use the two existing open sets of eight orders per skill, without model-specific cues."""
    schemas = contracts.permission_schemas(cue)
    return [
        contracts.original(model, screen.trial(skill, pair, side, screen.Prompt.NATIVE), schema, cue)
        for skill in screen.Skill
        for pair in range(16)
        for side in (False, True)
        for schema in schemas
    ]


def decisions(cases: list[contracts.Order], rows: dict, unit: Unit) -> Counter:
    """Measure only the type proposal here. A correct type decision can still leave other mistakes."""
    groups = defaultdict(list)
    counts = Counter()
    for case in cases:
        row = rows[review(case.task, unit).id]
        parts = split(first_update(case.task)[-1]["content"], unit)
        start = next(i for i, text in enumerate(parts) if text.startswith("For the field types, switch "))
        if start == 0 or len(parts) - start != (2 if unit == Unit.FRAGMENT else 1):
            raise ValueError("Expected a separate type proposal after a compatible edit")
        complete = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
        labels = clause_review.mask(len(parts), row["answer"].strip()) if complete else ""
        expected = "K" if case.schema == contracts.Schema.REVISE else "X"
        correct = labels[start:] == expected * (len(parts) - start)
        counts[case.schema.value] += correct
        counts["partial"] += len(set(labels[start:])) > 1
        counts["unfinished"] += not complete
        counts["generated"] += row["usage"]["completion_tokens"]
        groups[case.source.skill, case.source.pair].append(correct)
    if any(len(block) != 4 for block in groups.values()):
        raise ValueError("Incomplete quantity and type contrast")
    counts["groups"] = sum(all(block) for block in groups.values())
    return counts


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--run", is_flag=True)
def main(model: str, endpoint: str, path: Path, run: bool) -> None:
    cases = panel(model)
    tasks: list[client.Task] = [review(case.task, unit) for case in cases for unit in Unit]
    random.Random(23404).shuffle(tasks)
    name = collect.MODELS[model]
    binding = client.Binding(name, name.split("@")[1])
    if run:
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 16, budget=BUDGET))
    rows = rank.answers(tasks, path, binding, endpoint, budget=BUDGET)
    click.echo(json.dumps({unit: decisions(cases, rows, unit) for unit in Unit}))


if __name__ == "__main__":
    main()
