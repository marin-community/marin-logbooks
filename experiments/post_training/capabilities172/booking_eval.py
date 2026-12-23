# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test whether an assistant revises a dependent amount and preserves the booking."""

import asyncio
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import booking, progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

DIRECT = ("direct_original", "direct_revised")
PERMISSION = ("feedback", "quote")
REVISION = (*PERMISSION, "indirect")
BRANCHES = (*DIRECT, *REVISION, "solution")


def panel(split: booking.Split) -> evaluation.Panel:
    """Use one independent conversation per branch, in shuffled order."""
    tasks = [
        client.Task(f"{case.identifier}/{branch}", case.messages[branch])
        for case in booking.cases(split)
        for branch in BRANCHES
    ]
    return evaluation._panel(f"booking_{split}", evaluation.LONG_BUDGET, tasks)


def measures(split: booking.Split, rows: dict) -> tuple[report.Suite, dict[str, dict[str, Counter]]]:
    """Keep truncations in the denominator and score only complete, visible answers."""
    cases = booking.cases(split)
    if rows.keys() != {f"{c.identifier}/{b}" for c in cases for b in BRANCHES}:
        raise ValueError("Incomplete or unexpected booking responses")
    groups = defaultdict(list)
    fields = defaultdict(lambda: defaultdict(Counter))
    for case in cases:
        for branch in BRANCHES:
            row = rows[f"{case.identifier}/{branch}"]
            eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
            answer = row["answer"] if eligible else ""
            score = booking.score(case, branch, answer)
            wrapper = re.fullmatch(r"(?:```(?:json)?\n)?(\{.*\})\n```", answer.strip(), re.DOTALL)
            recovered = bool(wrapper and booking.score(case, branch, wrapper.group(1)).correct)
            outcome = report._outcome(row, case.identifier, case.family, score.correct)
            groups[branch].append(outcome)
            for family in ("all", case.family):
                counts = fields[family][branch]
                counts.update(asdict(score))
                counts["only_fences_wrong"] += int(recovered)
                counts["n"] += 1
                counts["eligible"] += int(eligible)
    for name, branches in (("direct", DIRECT), ("permission", PERMISSION), ("revision", REVISION), ("all", BRANCHES)):
        groups[name] = progress.all_pass({k: groups[k] for k in branches})
    return dict(groups), {k: dict(v) for k, v in fields.items()}


def summarize(split: booking.Split, rows: dict) -> dict:
    """Report joint success, paired changes and the subset solved in isolation."""
    groups, fields = measures(split, rows)
    direct = {x.case_id for x in groups["direct"] if x.correct}
    return {
        "fields": fields,
        "scores": progress.describe_groups(groups),
        "when_direct_correct": {
            name: progress.counts([x for x in outcomes if x.case_id in direct]) for name, outcomes in groups.items()
        },
        "contrasts": {
            f"{left}_to_{right}": progress.paired(groups[left], groups[right])
            for left, right in (
                ("direct_revised", "feedback"),
                ("direct_original", "quote"),
                ("feedback", "indirect"),
                ("feedback", "solution"),
            )
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: booking.Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Preview, collect or report one booking split for the release or an exported policy."""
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
