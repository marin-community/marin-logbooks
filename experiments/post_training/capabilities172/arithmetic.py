# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure whether Snowball computes both versions of a changed word problem."""

import asyncio
import json
from collections import defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, word_arithmetic
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

SEED = 1722028
FORMATS = ("story", "expression")


def branches(problem: word_arithmetic.Problem) -> dict[str, tuple[str, str, str]]:
    """Supply the presented task, target, and the paired world's answer."""
    result = {}
    for name, world, other in (
        ("original", problem.original, problem.changed),
        ("changed", problem.changed, problem.original),
    ):
        result[f"story_{name}"] = (world.story, world.answer, other.answer)
        result[f"expression_{name}"] = (world.expression, world.answer, other.answer)
    return result


def panels() -> list[evaluation.Panel]:
    """Cross matched stories and expressions with the two generation limits."""
    tasks = []
    for problem in word_arithmetic.problems(SEED):
        for variant, (prompt, _, _) in branches(problem).items():
            text = f"{prompt}\n{evaluation.NUMERIC_INSTRUCTION}"
            tasks.append(client.Task(f"{problem.case_id}/{variant}", ({"role": "user", "content": text},)))
    long = evaluation._panel("arithmetic_long", evaluation.LONG_BUDGET, tasks)
    return [long, evaluation.Panel("arithmetic_short", evaluation.SHORT_BUDGET, long.tasks)]


def measure(rows: dict) -> report.Suite:
    """Score independent answers and both members of each operand change."""
    suite = defaultdict(list)
    for problem in word_arithmetic.problems(SEED):
        for variant, (_, expected, other) in branches(problem).items():
            row = rows[f"{problem.case_id}/{variant}"]
            text = row["answer"].strip()
            suite[variant].append(report._outcome(row, problem.case_id, problem.domain, text == expected, text == other))
    for style in FORMATS:
        suite[f"both_{style}"] = progress.all_pass(
            {variant: suite[f"{style}_{variant}"] for variant in ("original", "changed")}
        )
    return dict(suite)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=72)
@click.option("--preview", is_flag=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, preview: bool) -> None:
    """Submit the matched panels and save each contrast with case-level uncertainty."""
    binding = evaluation.model(receipt)
    plan = panels()
    missing = []
    for panel in plan:
        prior = client.load_rows(directory / (panel.name + ".jsonl"), panel.tasks, binding, panel.budget, endpoint)
        if len(prior) < len(panel.tasks):
            missing.append(panel)
        click.echo(f"{panel.name} {len(panel.tasks)} decisions")
    if preview:
        return
    if missing:
        asyncio.run(evaluation.run(missing, binding, endpoint, directory, workers))
    results = {}
    suites = {}
    for panel in plan:
        path = directory / (panel.name + ".jsonl")
        suite = measure(client.load_rows(path, panel.tasks, binding, panel.budget, endpoint))
        suites[panel.name] = suite
        results[panel.name] = {
            "scores": {name: progress.counts(group) for name, group in suite.items()},
            "expression_vs_story": progress.paired(suite["both_story"], suite["both_expression"]),
        }
        click.echo({name: progress.counts(group)["correct"] for name, group in suite.items()})
    results["long_vs_short"] = {
        key: progress.paired(suites["arithmetic_short"][key], suites["arithmetic_long"][key])
        for key in suites["arithmetic_long"]
    }
    (directory / "arithmetic-summary.json").write_text(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
