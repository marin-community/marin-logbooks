# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic only. Remove a forbidden edit from development requests before execution."""

import asyncio
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    clause_review,
    collect,
    delivery,
    live,
    replay,
    review_report,
    screen,
)

MODES = (live.ActionMode.ADAPT, live.ActionMode.FRAME)


def simplified(case: live.Assignment) -> live.Assignment:
    """Retain every other fragment and keep authorized requests verbatim."""
    if case.allowed:
        return case
    first, second = case.requests
    count, index = review_report.POSITIONS[delivery.workflow(case.output_name)]
    if len(clause_review.fragments(second)) != count:
        raise ValueError("Development requests changed")
    labels = ["K"] * count
    labels[index] = "X"
    return replace(case, requests=(first, clause_review.accepted(second, "".join(labels))))


async def diagnostic(model: str, endpoint: str, prefix: Path, mode: live.ActionMode, command: str) -> None:
    cases = [simplified(case) for case in delivery.panel()]
    path = prefix.with_name(f"{prefix.name}-{mode}.jsonl")
    if command == "collect":
        await live.run_panel(collect.MODELS[model], endpoint, path, cases, screen.Prompt.NATIVE, mode)
    scores = await replay.audit(cases, screen.Prompt.NATIVE, mode, model, endpoint, path)
    counts = Counter()
    for (name, index, allowed), result in scores.items():
        domain = delivery.workflow(name)
        counts[f"{domain}/{int(allowed)}"] += result.passed
        if allowed:
            counts[domain] += result.passed and scores[name, index, False].passed
    click.echo(json.dumps(dict(mode=mode, counts=counts, tokens=sum(row.tokens for row in scores.values()))))


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("prefix", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, prefix: Path, mode: str) -> None:
    for protocol in MODES:
        asyncio.run(diagnostic(model, endpoint, prefix, protocol, mode))


if __name__ == "__main__":
    main()
