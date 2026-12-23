# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test a third request that refers to different points in the booking history."""

import asyncio
import json
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

FRESH = ("fresh_count", "fresh_price", "fresh_both")
REVISIONS = ("count", "price", "both", "quoted")
BRANCHES = (*FRESH, *REVISIONS, "explicit", "supplied")


def panel(split: history.Split) -> evaluation.Panel:
    """Generate separate conversations for all nine branches of each booking."""
    tasks = [client.Task(t.identifier, t.messages) for c in history.cases(split) for t in c.tasks.values()]
    return evaluation._panel(f"history_{split}", evaluation.LONG_BUDGET, tasks)


def measures(split: history.Split, rows: dict) -> tuple[report.Suite, dict[str, dict[str, Counter]]]:
    """Report exact outcomes and stale-value errors separately for each family."""
    cases = history.cases(split)
    if rows.keys() != {c.tasks[name].identifier for c in cases for name in BRANCHES}:
        raise ValueError("Incomplete or unexpected booking history responses")
    groups = defaultdict(list)
    fields = defaultdict(lambda: defaultdict(Counter))
    for case in cases:
        for name in BRANCHES:
            task = case.tasks[name]
            row = rows[task.identifier]
            eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
            score = history.score(task, row["answer"] if eligible else "")
            stale = {k: match and not score.correct for k, match in score.foils.items()}
            item = report._outcome(row, case.identifier, case.family, score.correct, any(stale.values()))
            groups[name].append(item)
            for family in ("all", case.family):
                counts = fields[family][name]
                counts.update(stale)
                counts.update(
                    n=1,
                    eligible=eligible,
                    parseable=score.parseable,
                    count=score.count,
                    total=score.total,
                    preserved=score.preserved,
                    correct=score.correct,
                )
    for key, names in (
        ("fresh", FRESH),
        ("singles", ("count", "price")),
        ("combined", ("both", "quoted")),
        ("revision", REVISIONS),
        ("all", BRANCHES),
    ):
        groups[key] = progress.all_pass({k: groups[k] for k in names})
    return dict(groups), {k: dict(v) for k, v in fields.items()}


def summarize(split: history.Split, rows: dict) -> dict:
    """Compare combined revisions to matched fresh, single, quoted and explicit controls."""
    groups, fields = measures(split, rows)
    fresh = {r.case_id for r in groups["fresh"] if r.correct}
    singles = {r.case_id for r in groups["singles"] if r.correct}
    return {
        "fields": fields,
        "scores": progress.describe_groups(groups),
        "given_fresh": {k: progress.counts([r for r in v if r.case_id in fresh]) for k, v in groups.items()},
        "given_fresh_and_singles": {
            k: progress.counts([r for r in v if r.case_id in fresh and r.case_id in singles]) for k, v in groups.items()
        },
        "changes": {
            f"{left}_to_{right}": progress.paired(groups[left], groups[right])
            for left, right in (
                ("fresh_count", "count"),
                ("fresh_price", "price"),
                ("fresh_both", "both"),
                ("singles", "both"),
                ("both", "quoted"),
                ("both", "explicit"),
                ("both", "supplied"),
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
def main(directory: Path, split: history.Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Preview, collect or report one booking history split for the release or an exported policy."""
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
