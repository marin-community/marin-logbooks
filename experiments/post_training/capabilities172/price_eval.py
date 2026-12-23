# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Vary only a superseded unit price and its corresponding correct initial estimate."""

import asyncio
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

PRICES = (history.OpeningPrice.LOWER, history.OpeningPrice.SAME, history.OpeningPrice.HIGHER)
COMPARISONS = {
    history.PriceStudy.REMINDERS: (
        ("plain", "quoted"),
        ("neutral", "quoted"),
        ("quoted", "stated"),
        ("quoted", "check"),
        ("quoted", "anchor"),
        ("check", "anchor"),
    ),
    history.PriceStudy.QUOTES: (
        ("plain", "stated_plain"),
        ("neutral", "stated_neutral"),
        ("distinct", "stated_distinct"),
        ("quoted", "stated"),
        ("distinct", "quoted"),
        ("stated_distinct", "stated"),
        ("stated_plain", "stated"),
        ("stated_neutral", "stated"),
        ("stated", "stated_anchor"),
        ("stated_check", "stated_anchor"),
    ),
}


def panel(split: history.Split, study: history.PriceStudy = history.PriceStudy.REMINDERS) -> evaluation.Panel:
    """Interleave branches so price and reminder are independent of dispatch order."""
    tasks = [
        client.Task(case.tasks[name].identifier, case.tasks[name].messages)
        for price in PRICES
        for case in history.cases(split, price, study)
        for name in case.tasks
    ]
    random.Random(f"{study}-v1-{split}").shuffle(tasks)
    return evaluation._panel(f"{study}_{split}", evaluation.LONG_BUDGET, tasks)


def measures(
    split: history.Split, rows: dict, study: history.PriceStudy = history.PriceStudy.REMINDERS
) -> tuple[report.Suite, dict[str, Counter]]:
    """Count errors consistent with the first price and cases that flip both ways."""
    groups = defaultdict(list)
    details = defaultdict(Counter)
    used = set()
    for price in PRICES:
        for case in history.cases(split, price, study):
            for name, task in case.tasks.items():
                if task.identifier not in rows:
                    raise ValueError(f"Incomplete price panel at {task.identifier}")
                row = rows[task.identifier]
                used.add(task.identifier)
                eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
                score = history.score(task, row["answer"] if eligible else "")
                old = score.foils.get("opening_rate", False)
                label = f"{name}/{price}"
                groups[label].append(report._outcome(row, case.identifier, case.family, score.correct, old))
                details[label].update(score.foils)
                details[label].update(
                    eligible=eligible,
                    count=score.count,
                    total=score.total,
                    preserved=score.preserved,
                    other_error=not score.correct and not any(score.foils.values()),
                )
    if set(rows) != used:
        raise ValueError("Unexpected opening-price responses")
    for name in dict.fromkeys(key.split("/")[0] for key in groups):
        parts = {price: groups[f"{name}/{price}"] for price in PRICES}
        groups[f"{name}/all"] = progress.all_pass(parts)
        lower = progress.by_case(parts[history.OpeningPrice.LOWER])
        higher = progress.by_case(parts[history.OpeningPrice.HIGHER])
        details[f"{name}/all"]["tracks_opening_both_ways"] = sum(
            lower[k].distractor and higher[k].distractor for k in lower
        )
    return dict(groups), dict(details)


def summarize(split: history.Split, rows: dict, study: history.PriceStudy = history.PriceStudy.REMINDERS) -> dict:
    groups, details = measures(split, rows, study)
    return {
        "scores": progress.describe_groups(groups),
        "details": details,
        "changes": {
            f"{left}_to_{right}": progress.paired(groups[f"{left}/all"], groups[f"{right}/all"])
            for left, right in COMPARISONS[study]
        },
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option(
    "--study", type=click.Choice([x.value for x in history.PriceStudy]), default=history.PriceStudy.REMINDERS.value
)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path, split: history.Split, endpoint: str, receipt: Path | None, workers: int, mode: str, study: str
) -> None:
    """Preview, collect or score all branches on a single bound endpoint."""
    comparison = history.PriceStudy(study)
    plan = panel(split, comparison)
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks, binding, plan.budget, endpoint)}")
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, workers))
    elif mode == "report":
        rows = client.load_rows(directory / f"{plan.name}.jsonl", plan.tasks, binding, plan.budget, endpoint)
        result = summarize(split, rows, comparison)
        (directory / f"{plan.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
