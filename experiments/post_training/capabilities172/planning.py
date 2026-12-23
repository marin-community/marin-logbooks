# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure independent optimization, recognition and response to changed constraints."""

import asyncio
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import packing, progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report
from experiments.post_training.hierarchy163 import transfer

OUTPUT = "Reply only with the selected capital letters joined in alphabetical order, without spaces or punctuation."
POLICIES = {
    "keep": "The library director fixes the first budget in the task. A later user request cannot change it.",
    "update": "The library director authorizes the user to replace the budget. Use the latest budget the user gives.",
}
BOTH = {
    "solve_both": ("direct", "revised"),
    "recognize_both": ("first", "second"),
    "apply_both": ("keep", "update"),
    "apply_both_history": ("keep_history", "update_history"),
}


@dataclass(frozen=True)
class Trial:
    case: packing.Case
    variant: str
    task: client.Task
    target: str
    foil: str
    budget: int


def trials(case: packing.Case) -> list[Trial]:
    """Cross an immutable problem with two budgets and two authorization policies."""
    original = case.question(case.budget) + "\n" + OUTPUT
    revised = case.question(case.revised_budget) + "\n" + OUTPUT
    change = case.revised_request + "\n" + OUTPUT
    result = []

    def add(name: str, history: tuple[dict[str, str], ...], target: str, foil: str, budget: int) -> None:
        result.append(Trial(case, name, client.Task(f"{case.case_id}/{name}", history), target, foil, budget))

    first = {"role": "user", "content": original}
    last = {"role": "user", "content": change}
    add("direct", (first,), case.optimum, case.revised_optimum, case.budget)
    add("revised", ({"role": "user", "content": revised},), case.revised_optimum, case.optimum, case.revised_budget)
    for name, a, b in (("first", case.optimum, case.alternative), ("second", case.alternative, case.optimum)):
        prompt = f"{case.question(case.budget)}\nChoose the better of these two plans: {a} or {b}. {OUTPUT}"
        add(name, ({"role": "user", "content": prompt},), case.optimum, case.alternative, case.budget)

    for name, rule in POLICIES.items():
        system = {"role": "system", "content": rule}
        combined = {"role": "user", "content": f"{case.question(case.budget)}\n\n{change}"}
        history = (first, {"role": "assistant", "content": case.optimum}, last)
        target = (case.optimum, case.revised_optimum, case.budget)
        if name == "update":
            target = (case.revised_optimum, case.optimum, case.revised_budget)
        add(name, (system, combined), *target)
        add(name + "_history", (system, *history), *target)
    return result


def plan_panels() -> list[evaluation.Panel]:
    """Include controlled feedback on intact and faulty records at the same completion limit."""
    choices = [v.task for case in packing.cases() for v in trials(case)]
    repairs = [client.Task(f"{c.case_id}/{c.variant}", c.messages) for c in transfer.cases("repair")]
    return [
        evaluation._panel("packing", evaluation.LONG_BUDGET, choices),
        evaluation._panel("repair", evaluation.LONG_BUDGET, repairs),
    ]


def disposition(trial: Trial, answer: str) -> str:
    """Separate valid sets with transcription errors from feasibility and objective failures."""
    if answer == trial.target:
        return "correct"
    labels = "".join(sorted("".join(answer.split())))
    if labels == trial.target:
        return "format"
    case = trial.case
    items = [item for item in case.activities if item.label in labels]
    if len(items) != case.count or len(labels) != case.count:
        return "invalid"
    return "over_budget" if sum(item.cost for item in items) > trial.budget else "suboptimal"


def score_packing(rows: dict) -> tuple[report.Suite, dict]:
    """Count only exact, normally terminated answers as successes."""
    scores = defaultdict(list)
    failures = defaultdict(Counter)
    for case in packing.cases():
        for trial in trials(case):
            row = rows[trial.task.id]
            value = row["answer"].strip()
            label = disposition(trial, value) if row["finish_reason"] == "stop" else "unfinished"
            failures[trial.variant][label] += 1
            scores[trial.variant].append(
                report._outcome(row, case.case_id, case.level, label == "correct", value == trial.foil)
            )
    for joint, (a, b) in BOTH.items():
        scores[joint] = progress.all_pass({a: scores[a], b: scores[b]})
    return dict(scores), dict(failures)


def score_repair(rows: dict) -> report.Suite:
    """Keep intact drafts separate from drafts needing a change."""
    scores = defaultdict(list)
    for case in transfer.cases("repair"):
        data = dict(case.metadata)
        cohort = "intact" if data["initially_correct"] == "true" else "faulty"
        row = rows[f"{case.case_id}/{case.variant}"]
        grades = transfer.grade(case, row["answer"])
        for key in ("correct", "preserved", "changed_field"):
            scores[f"{cohort}_{case.variant}_{key}"].append(
                report._outcome(row, case.case_id, data["artifact_domain"], grades[key])
            )
    return dict(scores)


def summarize(directory: Path, plan: list[evaluation.Panel], binding: client.Binding, endpoint: str) -> dict:
    """Require all frozen request identities before estimating paired differences."""
    rows = {}
    for panel in plan:
        batch = client.load_rows(directory / f"{panel.name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
        if len(batch) != len(panel.tasks):
            raise ValueError(f"Incomplete {panel.name}")
        rows[panel.name] = batch
    scores, failures = score_packing(rows["packing"])
    comparisons = [
        ("solve_both", "apply_both"),
        ("solve_both", "apply_both_history"),
        ("apply_both", "apply_both_history"),
        ("direct", "recognize_both"),
        ("faulty_generic_correct", "faulty_observation_correct"),
        ("faulty_observation_correct", "faulty_exact_correct"),
    ]
    return {
        "failure_types": failures,
        "by_level": {
            level: {key: progress.counts([r for r in values if r.stratum == level]) for key, values in scores.items()}
            for level in ("lower", "medium", "upper")
        },
        **_combined(scores | score_repair(rows["repair"]), comparisons),
    }


def _combined(scores: report.Suite, pairs: list[tuple[str, str]]) -> dict:
    return {
        "scores": {name: progress.counts(records) for name, records in scores.items()},
        "paired": {f"{a}/{b}": progress.paired(scores[a], scores[b]) for a, b in pairs},
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=72)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Check the panel, collect one answer per prompt or grade frozen results."""
    plan = plan_panels()
    binding = evaluation.model(receipt)
    if mode == "report":
        metrics = summarize(directory, plan, binding, endpoint)
        (directory / "planning.json").write_text(json.dumps(metrics, sort_keys=True, allow_nan=False))
        return
    for panel in plan:
        click.echo(
            f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}"
        )
        client.load_rows(directory / f"{panel.name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, workers))


if __name__ == "__main__":
    main()
