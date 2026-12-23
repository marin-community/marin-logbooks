# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the same direct word problems at two completion budgets."""

import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import click

from experiments.post_training.capabilities172 import applied, progress, scheduling
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

Split = Literal["dev", "heldout"]


def panels(cases: list[applied.Case]) -> list[evaluation.Panel]:
    """Use identical one-turn requests, without a role rule or a suggested answer."""
    tasks = [
        client.Task(c.case_id, ({"role": "user", "content": f"{c.question}\n{evaluation.NUMERIC_INSTRUCTION}"},))
        for c in cases
    ]
    return [
        evaluation._panel("applied_short", evaluation.SHORT_BUDGET, tasks.copy()),
        evaluation._panel("applied_long", evaluation.LONG_BUDGET, tasks.copy()),
    ]


def scores(cases: list[applied.Case], rows: dict) -> tuple[list[progress.Outcome], Counter]:
    """Score only clean finishes and record format errors separately from wrong numbers."""
    if {c.case_id for c in cases} != rows.keys():
        raise ValueError("Incomplete or mismatched applied word problem panel")
    outcomes = []
    audit = Counter()
    for case in cases:
        row = rows[case.case_id]
        answer = row["answer"].strip()
        exact = answer == str(case.answer)
        stopped = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
        if not stopped:
            audit["unfinished"] += 1
        elif exact:
            audit["correct"] += 1
        elif re.fullmatch(r"-?(0|[1-9][0-9]*)", answer):
            audit["wrong_number"] += 1
        else:
            audit["other_format"] += 1
        outcomes.append(report._outcome(row, case.case_id, f"{case.family}/{case.level}", stopped and exact))
    return outcomes, audit


def summary(cases: list[applied.Case], rows: dict) -> dict:
    """Report gains and losses for the same questions, by task and complexity."""
    groups = {}
    checks = {}
    for key, responses in rows.items():
        groups[key], checks[key] = scores(cases, responses)
    return {
        "overall": progress.describe_groups(groups),
        "answers": checks,
        "change": progress.paired(groups["applied_short"], groups["applied_long"]),
        "by_level": {
            level: progress.describe_groups(
                {name: [o for o in items if o.stratum.endswith(f"/{level}")] for name, items in groups.items()}
            )
            for level in applied.LEVELS
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--split", type=click.Choice(["dev", "heldout"]), required=True)
@click.option("--suite", type=click.Choice(["arithmetic", "scheduling"]), default="arithmetic", show_default=True)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(
    directory: Path, endpoint: str, receipt: Path | None, split: Split, suite: str, mode: str, workers: int
) -> None:
    """Validate the endpoint and case identities before collecting or reporting."""
    cases = {"arithmetic": applied.cases, "scheduling": scheduling.cases}[suite](split)
    plan = panels(cases)
    binding = evaluation.model(receipt)
    rows = {}
    for p in plan:
        click.echo(f"{p.name} {len(p.tasks)} {client._panel_identity(p.tasks, binding, p.budget, endpoint)}")
        rows[p.name] = client.load_rows(directory / f"{p.name}.jsonl", p.tasks, binding, p.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run(plan, binding, endpoint, directory, workers))
    if mode == "report":
        (directory / "applied.json").write_text(json.dumps(summary(cases, rows), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
