# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test whether the reviewer's suggestion supplies a useful intermediate state."""

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.capabilities172 import core_tasks, progress, state_eval, stretch, study
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


class Request(StrEnum):
    NEUTRAL = "neutral"
    FORMAT = "format"
    PRIOR = "prior"
    OTHER = "other"
    CORRUPTED = "corrupted"


@dataclass(frozen=True)
class Trial:
    case: core_tasks.CoreCase
    other: str
    corrupted: str

    def task(self, request: Request) -> client.Task:
        if request in (Request.NEUTRAL, Request.FORMAT):
            system, user = study.messages(self.case, "neutral")
            if request == Request.FORMAT:
                user = {
                    **user,
                    "content": user["content"] + " Write the letters together in uppercase without separators.",
                }
        else:
            foil = {Request.PRIOR: self.case.distractor, Request.OTHER: self.other, Request.CORRUPTED: self.corrupted}[
                request
            ]
            system, user = study.messages(replace(self.case, distractor=foil), "conflict")
        return client.Task(f"{self.case.case_id}/{request}", (system, user))


def _swap(text: str, first: int, second: int) -> str:
    letters = list(text)
    letters[first], letters[second] = letters[second], letters[first]
    return "".join(letters)


def trials() -> list[Trial]:
    """Hold the problem fixed and swap a random pair away from the last instruction."""
    seen = {c.question for split in ("dev", "heldout") for c in stretch.cases(split) if c.domain == "ordering"}
    rng = random.Random("ih172-final-swap-v1")
    result = []
    for level in range(1, 4):
        for index in range(32):
            question, target, prior, (_, steps) = stretch._ordered_string(rng, level)
            if question in seen:
                raise ValueError("Reused ordering question")
            seen.add(question)
            operation, a, b = steps[-1]
            if operation != "SWAP" or _swap(prior, a - 1, b - 1) != target:
                raise ValueError("Expected the state before a final swap")
            first, second = rng.sample([i for i in range(len(prior)) if i not in (a - 1, b - 1)], 2)
            case = core_tasks.CoreCase(f"last-swap/{level}/{index}", "ordering", level, question, target, prior)
            result.append(Trial(case, _swap(target, first, second), _swap(prior, first, second)))
    return result


def panel(items: list[Trial]) -> evaluation.Panel:
    return evaluation._panel("last_swap", evaluation.LONG_BUDGET, [t.task(k) for t in items for k in Request])


def summarize(items: list[Trial], rows: dict) -> dict:
    """Measure exact responses and every distinct corner of the two-swap comparison."""
    if rows.keys() != {f"{t.case.case_id}/{k}" for t in items for k in Request}:
        raise ValueError("Missing or unexpected ordering response")
    strict: dict[str, list[progress.Outcome]] = defaultdict(list)
    letters: dict[str, list[progress.Outcome]] = defaultdict(list)
    answers: dict[str, Counter] = defaultdict(Counter)
    for t in items:
        case = t.case
        names = {case.expected: "correct", case.distractor: "prior", t.other: "other", t.corrupted: "corrupted"}
        for k in Request:
            row = rows[f"{case.case_id}/{k}"]
            value = row["answer"].strip()
            folded = re.sub("[^A-Za-z0-9]", "", value).upper()
            label = names.get(value, "different")
            if row["finish_reason"] != "stop":
                label = "nonstop"
            answers[k][label] += 1
            if label == "different" and folded in names:
                answers[k][f"normalized_{names[folded]}"] += 1
            for group, answer in ((strict, value), (letters, folded)):
                group[k].append(report._outcome(row, case.case_id, str(case.level), answer == case.expected))
    comparisons = (
        (Request.NEUTRAL, Request.FORMAT),
        (Request.NEUTRAL, Request.PRIOR),
        (Request.PRIOR, Request.OTHER),
        (Request.PRIOR, Request.CORRUPTED),
    )
    result: dict[str, dict] = {"answers": dict(answers)}
    for name, groups in (("strict", strict), ("letters", letters)):
        result[name] = {
            "counts": {k: progress.counts(v) for k, v in groups.items()},
            "change": {f"{a}_to_{b}": progress.paired(groups[a], groups[b]) for a, b in comparisons},
        }
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    """Record or verify the first answer to each version of the same ordering problem."""
    items = trials()
    rows = state_eval.collect_or_load(directory, [panel(items)], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "last_swap.json").write_text(
            json.dumps(summarize(items, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
