# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask for one budget or one final allocation after a proposed budget change."""

import asyncio
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import packing, planning, progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

ORIGINAL_QUESTION = "Which activities maximize total expected attendance while staying within the budget?"
ASK = {
    "budget": "What is the applicable final budget? Reply only with the number, without units.",
    "plan": (
        f"Which single plan maximizes total expected attendance within the applicable final budget? {planning.OUTPUT}"
    ),
}


def trials(case: packing.Case) -> list[planning.Trial]:
    """Remove both optimization questions and ask a single question at the end."""
    facts = case.question(case.budget).replace(ORIGINAL_QUESTION + " ", "")
    change = f"I request that you change the budget to {case.revised_budget} credits. Keep all other facts unchanged."
    if "?" in facts:
        raise ValueError("The first request must contain only the facts")
    result = []
    for trial in planning.trials(case):
        if trial.variant not in planning.POLICIES:
            continue
        for kind, question in ASK.items():
            name = f"{trial.variant}_{kind}"
            user = {"role": "user", "content": f"{facts}\n\n{change}\n{question}"}
            task = client.Task(f"{case.case_id}/{name}", (trial.task.messages[0], user))
            item = replace(trial, task=task, variant=name)
            if kind == "budget":
                other = case.revised_budget if case.budget == trial.budget else case.budget
                item = replace(item, target=str(trial.budget), foil=str(other))
            result.append(item)
    return result


def scores(rows: dict) -> report.Suite:
    groups = defaultdict(list)
    for c in packing.cases():
        for trial in trials(c):
            row = rows[trial.task.id]
            answer = row["answer"].strip()
            groups[trial.variant].append(
                report._outcome(row, c.case_id, c.level, answer == trial.target, answer == trial.foil)
            )
    for kind in ASK:
        groups[f"both_{kind}"] = progress.all_pass({p: groups[f"{p}_{kind}"] for p in planning.POLICIES})
    return dict(groups)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str) -> None:
    """Collect one answer per request or rescore validated responses."""
    tasks = [trial.task for case in packing.cases() for trial in trials(case)]
    panel = evaluation._panel("single", evaluation.LONG_BUDGET, tasks)
    binding = evaluation.model(receipt)
    click.echo(f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks,binding,panel.budget,endpoint)}")
    rows = client.load_rows(directory / "single.jsonl", panel.tasks, binding, panel.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run([panel], binding, endpoint, directory, 72))
    if mode == "report":
        if len(rows) != len(panel.tasks):
            raise ValueError("Incomplete single-question control")
        groups = scores(rows)
        metrics = planning._combined(groups, [("both_budget", "both_plan")])
        metrics["by_level"] = {
            level: {k: progress.counts([o for o in g if o.stratum == level]) for k, g in groups.items()}
            for level in ("lower", "medium", "upper")
        }
        (directory / "single.json").write_text(json.dumps(metrics, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
