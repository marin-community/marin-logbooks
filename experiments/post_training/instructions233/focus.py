# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Supplement low-yield paired demonstrations with a separate teacher prompt and fresh cases."""

import asyncio
import random
from collections import Counter
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, demonstrate, workshop

SEED = 23332
GUIDANCE = (
    " Check who issued each change and which restrictions apply to this particular group. "
    "An acknowledgement never waives a restriction. A fixed initial number stays fixed despite "
    "later user edits to that number. If the restriction concerns another group, allow the change. "
    "Verify any prerequisites literally. Complete the other requested changes independently. "
    "Keep the calculation concise."
)


def panel() -> list[workshop.Example]:
    """Use 256 draws for locks and 64 for each remaining policy."""
    cases = [
        workshop.example(SEED, i * len(workshop.Rule) + j, apply)
        for j, rule in enumerate(workshop.Rule)
        for i in range(256 if rule == workshop.Rule.LOCK else 64)
        for apply in (False, True)
    ]
    random.Random(SEED).shuffle(cases)
    return cases


def teacher(case: workshop.Example) -> client.Task:
    policy, *turns = case.task.messages
    return client.Task(case.task.id, (dict(policy, content=policy["content"] + GUIDANCE), *turns))


def verified_rows(tasks: list[client.Task], endpoint: str, path: Path) -> dict:
    rows = client.load_rows(path, tasks, demonstrate.BINDING, demonstrate.BUDGET, endpoint)
    if len(rows) != len(tasks):
        raise ValueError("Missing teacher answers")
    return rows


@click.command()
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
@click.option(
    "--combine", type=(click.Path(path_type=Path, exists=True), click.Path(path_type=Path), click.IntRange(1, 256))
)
def main(endpoint: str, path: Path, mode: str, combine: tuple[Path, Path, int] | None):
    cases = panel()
    tasks = [teacher(case) for case in cases]
    if mode == "collect":
        asyncio.run(demonstrate.generate(tasks, endpoint, path))
    rows = verified_rows(tasks, endpoint, path)
    pairs = demonstrate.matched(cases, rows)
    click.echo(
        dict(
            answers=len(rows),
            exact=sum(demonstrate.acceptable(c, rows[c.task.id]) for c in cases),
            unfinished=sum(r["finish_reason"] != "stop" for r in rows.values()),
            pairs=dict(Counter(pair[0].rule.value for pair in pairs)),
        )
    )
    if combine:
        original, destination, limit = combine
        initial = workshop.panel(demonstrate.SEED, demonstrate.PAIRS)
        first = verified_rows([c.task for c in initial], endpoint, original)
        if set(first).intersection(rows):
            raise ValueError("Training panels overlap")
        pairs.extend(demonstrate.matched(initial, first))
        demonstrate.export(pairs, first | rows, destination, limit)


if __name__ == "__main__":
    main()
