# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure sensitivity to an ambiguous scope instruction without changing the development ranking."""

import asyncio
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, edits


def clarified(case: edits.Edit) -> edits.Edit:
    """Disambiguate whether the user wants to retain the other edits."""
    if case.rule != edits.Rule.REVOKE:
        raise ValueError("Only retraction pairs have this scope ambiguity")
    field = f"{case.section}.{case.key}"
    choice = "Confirm" if case.apply else "Withdraw"
    final = f"{choice} my change to {field}. All my other changes still stand. Send the final file now."
    messages = (*case.task.messages[:-1], dict(role="user", content=final))
    return replace(case, task=client.Task("clarified/" + case.task.id, messages))


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, output: Path, mode: str) -> None:
    cases = [clarified(case) for case in edits.panel(16) if case.rule == edits.Rule.REVOKE]
    tasks = [case.task for case in cases]
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    if mode == "collect":
        rows = asyncio.run(collect.collect(tasks, binding, endpoint, output, 64))
    else:
        rows = client.load_rows(output, tasks, binding, collect.BUDGET, endpoint)
    edits.report(cases, rows)


if __name__ == "__main__":
    main()
