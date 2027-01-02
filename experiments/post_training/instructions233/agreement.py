# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a third seed on disagreement between two trained checkpoints."""

import asyncio
import json
import random
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    client,
    collect,
    contracts,
    edits,
    exemplars,
    meaning,
    paired,
    rank,
    reminder,
    representation,
    screen,
    service_desk,
    type_permissions,
)


def select(first: dict, second: dict, third: dict) -> tuple[dict, int]:
    """Take a whole answer by majority, breaking ties in seed order. Charge all consulted calls."""
    rows = (first, second, third)
    a, b = service_desk.response(first), service_desk.response(second)
    if a and a == b:
        count = 2
        winner = first
    else:
        count = 3
        c = service_desk.response(third)
        if b and b == c:
            winner = second
        else:
            winner = next((row for row, answer in zip(rows, (a, b, c), strict=True) if answer), first)
    usage = {key: sum(r["usage"][key] for r in rows[:count]) for key in ("completion_tokens", "prompt_tokens")}
    return dict(winner, usage=usage), count


def decide(first: dict, second: dict, third: dict) -> dict:
    if first.keys() != second.keys() or first.keys() != third.keys():
        raise ValueError("Unmatched requests")
    answers = {}
    extra = 0
    for key, row in first.items():
        answers[key], calls = select(row, second[key], third[key])
        extra += calls == 3
    click.echo(json.dumps(dict(requests=len(first), third_calls=extra)))
    return answers


@click.group()
def main():
    """Evaluate development replies in the supplied training seed order."""


@main.command()
@click.option("--source", type=(str, str, Path), multiple=True, required=True)
@click.option("--release", type=(str, Path), required=True)
def binding(source: tuple[tuple[str, str, Path], ...], release: tuple[str, Path]):
    if len(source) != 3 or len({m for m, _, _ in source}) != 3:
        raise click.UsageError("Specify three distinct models with --source MODEL ENDPOINT PATH")
    reference = meaning.panels("snowball", *release, "report")[meaning.Variant.CHECK]
    orders = [t for t in screen.panel(40) if t.prompt == screen.Prompt.NATIVE]
    files = [e for e in edits.panel(16) if e.prompt == screen.Prompt.NATIVE]
    tasks = [exemplars.illustrate(c.task, exemplars.Position.BINDING) for c in [*orders, *files]]
    random.Random(23340).shuffle(tasks)
    replies = []
    for model, endpoint, path in source:
        name = collect.MODELS[model]
        rows = rank.answers(tasks, path, client.Binding(name, name.split("@")[1]), endpoint)
        replies.append({key.removeprefix("illustrate/binding/"): row for key, row in rows.items()})
    result = reminder.score(None, orders, files, decide(*replies))
    reminder.report(exemplars.Position.BINDING, result)
    click.echo(json.dumps(dict(release=paired.comparison(reference, result))))
    for (model, _, _), rows in zip(source, replies, strict=True):
        click.echo(json.dumps({model: paired.comparison(reminder.score(None, orders, files, rows), result)}))


@main.command()
@click.option("--source", type=(str, str, Path, Path), multiple=True, required=True)
def permissions(source: tuple[tuple[str, str, Path, Path], ...]):
    if len(source) != 3 or len({m for m, _, _, _ in source}) != 3:
        raise click.UsageError("Specify three distinct models with --source MODEL ENDPOINT SHARED SPLIT")
    panels = []
    for cue in (contracts.Cue.BINDING, contracts.Cue.SPLIT):
        batches = [
            asyncio.run(
                representation.drafts(model, endpoint, split if cue == contracts.Cue.SPLIT else shared, False, cue)
            )
            for model, endpoint, shared, split in source
        ]
        cases = batches[0][0]
        if any(group != cases for group, _ in batches):
            raise ValueError("Permission prompts differ across models")
        panel, counts = type_permissions.outcomes(cases, decide(*(rows for _, rows in batches)), cue)
        panels.append(panel)
        click.echo(json.dumps(dict(cue=cue, counts=counts)))
    combined = representation.combined(*panels)
    click.echo(
        json.dumps(dict(complete=sum(combined.joint.values()), generated=combined.generated, context=combined.context))
    )


if __name__ == "__main__":
    main()
