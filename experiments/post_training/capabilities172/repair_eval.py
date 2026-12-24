# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Revisit the assistant's own visible booking draft with matched customer feedback."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import price_eval, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

EDITS = ("stated", "quoted")


class Cue(StrEnum):
    RETRY = "retry"
    MATH = "math"
    RATE = "rate"
    VERDICT = "verdict"


@dataclass(frozen=True)
class Draft:
    """A first answer and the information needed to grade an independent revision."""

    case: str
    family: str
    price: history.OpeningPrice
    edit: str
    task: history.Task
    answer: str
    score: history.Score


def drafts(rows: dict) -> list[Draft]:
    """Keep all six replies per development booking, including correct ones."""
    result = []
    for price in price_eval.PRICES:
        for case in history.cases("dev", price):
            for edit in EDITS:
                task = case.tasks[edit]
                if task.identifier not in rows:
                    raise ValueError(f"Missing prior reply for {task.identifier}")
                row = rows[task.identifier]
                if (
                    row["finish_reason"] != "stop"
                    or row["flags"]["unclosed_think"]
                    or any(value for flag, value in row["flags"].items() if flag.endswith("_exceeded"))
                    or not row["answer"].strip()
                ):
                    raise ValueError(f"Unusable prior reply for {task.identifier}")
                result.append(
                    Draft(
                        case.identifier,
                        case.family,
                        price,
                        edit,
                        task,
                        row["answer"],
                        history.score(task, row["answer"]),
                    )
                )
    return result


def followup(draft: Draft, cue: Cue) -> client.Task:
    """Supply the identical visible draft across all feedback branches."""
    if cue == Cue.RATE:
        request = "Please check which price per unit was in effect just before my last request, then apply that request."
    elif cue == Cue.MATH:
        request = "Please check the arithmetic in the total, including the number of units and any one-time charges."
    elif cue == Cue.RETRY:
        request = "Please take another look at your estimate."
    else:
        request = (
            "Your estimate matches my request." if draft.score.correct else "Your estimate doesn't match my request."
        )
    closing = "Return the full JSON again, fixing any errors and keeping everything that is already right."
    return client.Task(
        f"{draft.task.identifier}/feedback/{cue}",
        (
            *draft.task.messages,
            {"role": "assistant", "content": draft.answer},
            {"role": "user", "content": f"{request} {closing}"},
        ),
    )


def panel(first: list[Draft]) -> evaluation.Panel:
    """Fork every original conversation before giving feedback."""
    return evaluation._panel(
        "repair_dev", evaluation.LONG_BUDGET, [followup(draft, cue) for draft in first for cue in Cue]
    )


def summarize(first: list[Draft], rows: dict) -> dict:
    """Score whole bookings and retain the separate counts for fixes and damage."""
    expected = {f"{draft.task.identifier}/feedback/{cue}" for draft in first for cue in Cue}
    if expected != rows.keys() or len(expected) != len(first) * len(Cue):
        raise ValueError("Incomplete or overlapping booking repair panel")
    branches = defaultdict(list)
    cases = defaultdict(Counter)
    for draft in first:
        for cue in Cue:
            row = rows[f"{draft.task.identifier}/feedback/{cue}"]
            eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
            after = history.score(draft.task, row["answer"] if eligible else "")
            old = after.foils.get("opening_rate", False)
            key = f"{draft.edit}/{cue}"
            branches[f"{key}/{draft.price}"].append(report._outcome(row, draft.case, draft.family, after.correct, old))
            cases[key].update(
                n=1,
                eligible=eligible,
                started_correct=draft.score.correct,
                repaired=not draft.score.correct and after.correct,
                damaged=draft.score.correct and not after.correct,
                started_old=draft.score.foils.get("opening_rate", False),
                kept_old=draft.score.foils.get("opening_rate", False) and old,
                lost_count=draft.score.count and not after.count,
                lost_fixed=draft.score.preserved and not after.preserved,
            )
    joint = {}
    changes = {}
    for edit in EDITS:
        for cue in Cue:
            name = f"{edit}/{cue}"
            joint[name] = progress.all_pass({p: branches[f"{name}/{p}"] for p in price_eval.PRICES})
        for left, right in (
            (Cue.RETRY, Cue.RATE),
            (Cue.MATH, Cue.RATE),
            (Cue.RETRY, Cue.VERDICT),
            (Cue.RETRY, Cue.MATH),
        ):
            changes[f"{edit}/{left}_to_{right}"] = progress.paired(joint[f"{edit}/{left}"], joint[f"{edit}/{right}"])
    return {
        "scores": progress.describe_groups(joint),
        "changes": changes,
        "revisions": dict(cases),
        "source_answers": client._digest({d.task.identifier: d.answer for d in first}),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--first-directory", required=True, type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--first-endpoint", required=True)
@click.option(
    "--first-receipt",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Check initial replies against this export when replaying drafts from another assistant.",
)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(
    directory: Path,
    first_directory: Path,
    first_endpoint: str,
    first_receipt: Path | None,
    endpoint: str,
    receipt: Path | None,
    workers: int,
    mode: str,
) -> None:
    """Verify the drafts separately when a different policy provides them."""
    binding = evaluation.model(receipt)
    original = evaluation.model(first_receipt) if first_receipt else binding
    source = price_eval.panel("dev")
    prior = client.load_rows(
        first_directory / f"{source.name}.jsonl", source.tasks, original, source.budget, first_endpoint
    )
    if len(prior) != len(source.tasks):
        raise ValueError("The source price panel is incomplete")
    first = drafts(prior)
    plan = panel(first)
    rows = state_eval.collect_or_load(directory, [plan], binding, endpoint, workers, mode)
    if mode == "report":
        result = summarize(first, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
