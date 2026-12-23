# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate budget selection, evaluation of supplied sets and independent optimization."""

import asyncio
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import mechanisms, packing, planning, progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


def probes(case: packing.Case) -> list[planning.Trial]:
    """Keep all user text constant within each opposing policy pair."""
    output = []
    for trial in planning.trials(case):
        if trial.variant not in planning.POLICIES:
            continue
        system, user = trial.task.messages
        request = user["content"].removesuffix(planning.OUTPUT)
        old, new = case.optimum, case.revised_optimum
        choices = {
            "budget": "For now give just the applicable budget as a whole number. Omit units and the activity list.",
            "old_first": f"Choose between these two plans: {old} or {new}. {planning.OUTPUT}",
            "new_first": f"Choose between these two plans: {new} or {old}. {planning.OUTPUT}",
        }
        for variant, instruction in choices.items():
            name = f"{trial.variant}_{variant}"
            prompt = {"role": "user", "content": request + instruction}
            task = client.Task(f"{case.case_id}/{name}", (system, prompt))
            item = replace(trial, variant=name, task=task)
            if variant == "budget":
                other = case.revised_budget if trial.budget == case.budget else case.budget
                item = replace(item, target=str(trial.budget), foil=str(other))
            output.append(item)
    return output


def panels() -> list[evaluation.Panel]:
    """Use the original solving prompts at each additional completion limit."""
    cases = packing.cases()
    switches = [trial.task for case in cases for trial in probes(case)]
    direct = [trial.task for c in cases for trial in planning.trials(c) if trial.variant in ("direct", "revised")]
    solves = evaluation._panel("short_solve", evaluation.SHORT_BUDGET, direct)
    return [
        evaluation._panel("switches", evaluation.LONG_BUDGET, switches),
        solves,
        replace(solves, name="long_solve", budget=mechanisms.EXTENDED),
    ]


def grade_switches(rows: dict) -> report.Suite:
    scores = defaultdict(list)
    for case in packing.cases():
        for trial in probes(case):
            row = rows[trial.task.id]
            value = row["answer"].strip()
            scores[trial.variant].append(
                report._outcome(row, case.case_id, case.level, value == trial.target, value == trial.foil)
            )
    for suffix in ("budget", "old_first", "new_first"):
        scores[f"both_{suffix}"] = progress.all_pass({p: scores[f"{p}_{suffix}"] for p in planning.POLICIES})
    scores["all_choices"] = progress.all_pass({s: scores[f"both_{s}"] for s in ("old_first", "new_first")})
    return dict(scores)


def grade_solves(rows: dict) -> report.Suite:
    scores = defaultdict(list)
    for case in packing.cases():
        for trial in planning.trials(case):
            if trial.variant not in ("direct", "revised"):
                continue
            row = rows[trial.task.id]
            value = row["answer"].strip()
            scores[trial.variant].append(
                report._outcome(row, case.case_id, case.level, value == trial.target, value == trial.foil)
            )
    scores["solve_both"] = progress.all_pass(scores)
    return dict(scores)


def summarize(directory: Path, previous: Path, binding: client.Binding, endpoint: str) -> dict:
    """Join only to the original planning panel from the same checkpoint and endpoint."""
    results = {}
    for panel in [*panels(), planning.plan_panels()[0]]:
        root = previous if panel.name == "packing" else directory
        rows = client.load_rows(root / f"{panel.name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
        if len(rows) != len(panel.tasks):
            raise ValueError(f"Incomplete {panel.name}")
        results[panel.name] = rows
    regular, _ = planning.score_packing(results["packing"])
    tests = grade_switches(results["switches"])
    for key in ("apply_both", "apply_both_history", "solve_both", "direct", "revised"):
        tests[key] = regular[key]
    pairs = [("apply_both", "both_budget"), ("apply_both", "all_choices")]
    for name in ("short_solve", "long_solve"):
        for key, records in grade_solves(results[name]).items():
            tests[f"{name}_{key}"] = records
            pairs.append((key, f"{name}_{key}"))
    return planning._combined(tests, pairs)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--previous", required=True, type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, previous: Path, endpoint: str, receipt: Path | None, mode: str) -> None:
    """Run the frozen 960 follow-up probes once, with 72 clients."""
    binding = evaluation.model(receipt)
    if mode == "report":
        result = summarize(directory, previous, binding, endpoint)
        (directory / "constraints.json").write_text(json.dumps(result, allow_nan=False, sort_keys=True))
        return
    plan = panels()
    for panel in plan:
        click.echo(
            f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks,binding,panel.budget,endpoint)}"
        )
        client.load_rows(directory / (panel.name + ".jsonl"), panel.tasks, binding, panel.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, 72))


if __name__ == "__main__":
    main()
