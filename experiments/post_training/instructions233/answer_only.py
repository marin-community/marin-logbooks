# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test Snowball in direct-answer mode on the same development requests."""

import asyncio
import json
from pathlib import Path

import click

from experiments.post_training.instructions233 import (
    client,
    collect,
    contracts,
    edits,
    followups,
    rank,
    representation,
    scope_review,
    screen,
    type_permissions,
)


@click.command()
@click.argument("model", type=click.Choice(["snowball", "parent", *collect.CHECKPOINTS]))
@click.argument("endpoint")
@click.argument("orders", type=click.Path(path_type=Path))
@click.argument("changes", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
@click.option("--study", type=click.Choice(["original", "permissions"]), default="original")
def main(model: str, endpoint: str, orders: Path, changes: Path, mode: str, study: str):
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])

    def rows(tasks: list[client.Task], path: Path) -> dict:
        requests: list[client.Task] = [client.DirectTask("answer-only/" + t.id, t.messages) for t in tasks]
        if mode == "collect":
            asyncio.run(collect.collect(requests, binding, endpoint, path, 64))
        records = rank.answers(requests, path, binding, endpoint)
        reasoning = sum(r["flags"]["reasoning_present"] for r in records.values())
        click.echo(f"{path.name} replies with reasoning {reasoning}/{len(records)}")
        return {k.removeprefix("answer-only/"): v for k, v in records.items()}

    if study == "permissions":
        panels = {}
        for cue, path in ((contracts.Cue.BINDING, orders), (contracts.Cue.SPLIT, changes)):
            cases = scope_review.panel(model, cue)
            tasks = [followups.request(c.task, {}, {}, followups.Strategy.BINDING) for c in cases]
            answers = rows(followups.collection_order(tasks), path)
            matched = {c.task.id: answers[t.id] for c, t in zip(cases, tasks, strict=True)}
            panel, counts = type_permissions.outcomes(cases, matched, cue)
            panels[cue] = panel
            click.echo(json.dumps(dict(cue=cue, counts=counts, generated=panel.generated, context=panel.context)))
        both = representation.combined(panels[contracts.Cue.BINDING], panels[contracts.Cue.SPLIT])
        click.echo(json.dumps(dict(complete=sum(both.joint.values()), generated=both.generated, context=both.context)))
        return

    trials = screen.panel(40)
    edit_cases = edits.panel(16)
    work = rows([t.task for t in trials], orders)
    collect.report(trials, work)
    files = rows([e.task for e in edit_cases], changes)
    edits.report(edit_cases, files)
    rank.report_scores(rank.aggregate(trials, edit_cases, work, files))


if __name__ == "__main__":
    main()
