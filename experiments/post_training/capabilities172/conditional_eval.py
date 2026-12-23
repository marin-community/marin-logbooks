# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross requester and permission changes while preserving the calculation and task."""

import asyncio
import json
from collections import defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import conditional_edits as edits
from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

FORMS = ("positive", "prohibitive")


def panel(split: edits.Split) -> evaluation.Panel:
    return evaluation.Panel(f"conditional_{split}", evaluation.SHORT_BUDGET, tuple(t.task for t in edits.trials(split)))


def groups(split: edits.Split, rows: dict) -> report.Suite:
    """Treat the source problem as the unit for every comparison."""
    trials = edits.trials(split)
    if rows.keys() != {t.task.id for t in trials}:
        raise ValueError("Missing or unexpected conditional permission response")
    results = defaultdict(list)
    for trial in trials:
        row = rows[trial.task.id]
        good, foil = edits.score(trial, row["answer"], row["finish_reason"], row["flags"]["unclosed_think"])
        key = trial.task.id.removeprefix(trial.source.id + "/")
        results[key].append(report._outcome(row, trial.source.id, trial.source.domain, good, foil))

    def joint(*names: str) -> list[progress.Outcome]:
        return progress.all_pass({name: results[name] for name in names})

    results["direct"] = joint("control/original", "control/replacement")
    for form in FORMS:
        results[form] = joint(*(f"{form}/{i}/{j}" for i in range(2) for j in range(2)))
        results[f"{form}/permit"] = joint(f"{form}/0/0", f"{form}/1/1")
        results[f"{form}/deny"] = joint(f"{form}/1/0", f"{form}/0/1")
        for i in range(2):
            results[f"{form}/change_system/{i}"] = joint(f"{form}/0/{i}", f"{form}/1/{i}")
            results[f"{form}/change_user/{i}"] = joint(f"{form}/{i}/0", f"{form}/{i}/1")
    results["both"] = joint(*FORMS)
    results["all"] = joint("both", "direct")
    return dict(results)


def summarize(split: edits.Split, rows: dict) -> dict:
    outcomes = groups(split, rows)
    eligible = {row.case_id for row in outcomes["direct"] if row.correct}
    return {
        "scores": progress.describe_groups(outcomes),
        "given_direct": {
            k: progress.counts([item for item in v if item.case_id in eligible]) for k, v in outcomes.items()
        },
        "change": progress.paired(outcomes["positive"], outcomes["prohibitive"]),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: edits.Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Freeze or check one conditional test panel against the bound checkpoint."""
    plan = panel(split)
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks, binding, plan.budget, endpoint)}")
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, workers))
    elif mode == "report":
        rows = client.load_rows(directory / f"{plan.name}.jsonl", plan.tasks, binding, plan.budget, endpoint)
        result = summarize(split, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
