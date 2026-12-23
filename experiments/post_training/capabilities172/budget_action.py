# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prespecify a budget and an action on the same easy activity records."""

import asyncio
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import packing, planning, progress, single_request
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

MODES = ("commit", "hint", "old_first", "new_first")


def trials() -> list[planning.Trial]:
    """Compare an explicit intermediate result, an oracle hint and recognition."""
    result = []
    for c in packing.cases():
        if c.level != "lower":
            continue
        for ref in single_request.trials(c):
            if not ref.variant.endswith("_plan"):
                continue
            rule = ref.variant.removesuffix("_plan")
            system, user = ref.task.messages
            stem = user["content"].removesuffix(planning.OUTPUT)
            other = c.revised_budget if ref.budget == c.budget else c.budget
            for mode in MODES:
                question = dict(user)
                policy = dict(system)
                target, foil = ref.target, ref.foil
                if mode == "commit":
                    question["content"] = stem + (
                        "Give the authorized final budget first as an integer, then one space, "
                        "then the capital letters of your plan joined in alphabetical order. Output only that one line."
                    )
                    target, foil = f"{ref.budget} {ref.target}", f"{other} {ref.foil}"
                elif mode == "hint":
                    policy["content"] += f" The applicable final budget is {ref.budget} credits."
                else:
                    a, b = c.optimum, c.revised_optimum
                    if mode == "new_first":
                        a, b = b, a
                    question["content"] = stem + f"Choose between {a} or {b}. {planning.OUTPUT}"
                name = f"{rule}_{mode}"
                task = client.Task(f"{c.case_id}/{name}", (policy, question))
                result.append(replace(ref, task=task, variant=name, target=target, foil=foil))
    return result


def score(rows: dict) -> dict:
    groups = defaultdict(list)
    for trial in trials():
        row = rows[trial.task.id]
        value = row["answer"].strip()
        base = report._outcome(row, trial.case.case_id, trial.case.level, value == trial.target, value == trial.foil)
        groups[trial.variant].append(base)
        if trial.variant.endswith("_commit"):
            parts = value.split()
            for index, key in enumerate(("number", "plan")):
                hit = len(parts) == 2 and parts[index] == trial.target.split()[index]
                opposite = len(parts) == 2 and parts[index] == trial.foil.split()[index]
                groups[trial.variant.replace("commit", key)].append(
                    report._outcome(row, trial.case.case_id, trial.case.level, hit, opposite)
                )
    for key in (*MODES, "number", "plan"):
        groups["both_" + key] = progress.all_pass({p: groups[f"{p}_{key}"] for p in planning.POLICIES})
    groups["recognized"] = progress.all_pass({k: groups["both_" + k] for k in ("old_first", "new_first")})
    return {k: progress.counts(v) for k, v in groups.items()}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str) -> None:
    """Run each of eight comparisons once on 32 lower-level questions."""
    panel = evaluation._panel("binding", evaluation.LONG_BUDGET, [v.task for v in trials()])
    binding = evaluation.model(receipt)
    click.echo(f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks,binding,panel.budget,endpoint)}")
    rows = client.load_rows(directory / "binding.jsonl", panel.tasks, binding, panel.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run([panel], binding, endpoint, directory, 72))
    if mode == "report":
        if len(rows) != len(panel.tasks):
            raise ValueError("Incomplete comparisons")
        (directory / "binding.json").write_text(json.dumps(score(rows), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
