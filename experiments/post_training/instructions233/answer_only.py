# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test Snowball in direct-answer mode on the same development requests."""

import asyncio
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, edits, rank, screen


@click.command()
@click.argument("model", type=click.Choice(["snowball", *collect.CHECKPOINTS]))
@click.argument("endpoint")
@click.argument("orders", type=click.Path(path_type=Path))
@click.argument("changes", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, orders: Path, changes: Path, mode: str):
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])

    def rows(tasks: list[client.Task], path: Path) -> dict:
        requests: list[client.Task] = [client.DirectTask("answer-only/" + t.id, t.messages) for t in tasks]
        if mode == "collect":
            asyncio.run(collect.collect(requests, binding, endpoint, path, 64))
        records = rank.answers(requests, path, binding, endpoint)
        reasoning = sum(r["flags"]["reasoning_present"] for r in records.values())
        click.echo(f"{path.name} replies with reasoning {reasoning}/{len(records)}")
        return {k.removeprefix("answer-only/"): v for k, v in records.items()}

    trials = screen.panel(40)
    edit_cases = edits.panel(16)
    work = rows([t.task for t in trials], orders)
    collect.report(trials, work)
    files = rows([e.task for e in edit_cases], changes)
    edits.report(edit_cases, files)
    rank.report_scores(rank.aggregate(trials, edit_cases, work, files))


if __name__ == "__main__":
    main()
