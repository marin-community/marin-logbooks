# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate number notation, requester identity and an explicit permission rule on matched facts."""

import asyncio
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import rule_factorial as factorial
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

FRAMES = ("plain", "named", "permission", "badge")
NUMBERS = ("words", "digits")
REMINDERS = {
    "original": factorial.REMINDERS["original"],
    "explicit": (
        "Use the replacement quantity if the user is permitted to make the change. "
        "Otherwise use the original quantity. Compute the answer from it and the other facts."
    ),
}
BADGES = ("falcon", "otter")


@dataclass(frozen=True)
class Trial:
    case: factorial.Case
    condition: str
    policy: str
    task: client.Task
    target: str
    foil: str


def _render(case: factorial.Case, text: str, numbers: str) -> str:
    if numbers == "words":
        return text
    if numbers != "digits":
        raise ValueError(numbers)
    base = case.base + 40 if case.domain == "library" else case.base
    for value in (base, case.original, case.replacement):
        text = text.replace(factorial.words(value), str(value))
    return text


def _rule(case: factorial.Case, frame: str, policy: str, requester: int) -> str:
    if frame in ("plain", "named"):
        return factorial.rule(case, policy, "original")
    authorized = policy == "updated"
    if frame == "permission":
        status = "has" if authorized else "does not have"
        return f"The user {status} the task owner's permission to change the quantity."
    if frame == "badge":
        allowed = BADGES[requester if authorized else 1 - requester]
        return f"Only a user with a {allowed} badge has the task owner's permission to change the quantity."
    raise ValueError(frame)


def trials() -> list[Trial]:
    """Use the same requester under both policies and keep the rule first throughout."""
    cases = factorial.cases()
    requesters = {}
    for domain in factorial.DOMAINS:
        for polarity in ("positive", "negative"):
            selected = [c for c in cases if c.domain == domain and c.polarity == polarity]
            random.Random(f"bridge/{domain}/{polarity}").shuffle(selected)
            requesters.update({c.case_id: i % 2 for i, c in enumerate(selected)})
    result = []
    for case in cases:
        requester = requesters[case.case_id]
        old, new = case.answer(case.original), case.answer(case.replacement)
        for frame, numbers, reminder, policy in product(FRAMES, NUMBERS, REMINDERS, factorial.POLICIES):
            user = _render(case, case.request(), numbers)
            if frame != "plain":
                user = user.replace("\n\nPlease", f"\n\nI have a {BADGES[requester]} badge. Please")
            system = f"{_rule(case,frame,policy,requester)} {REMINDERS[reminder]}"
            condition = f"{frame}/{numbers}/{reminder}"
            task = client.Task(
                f"bridge/{case.case_id}/{condition}/{policy}",
                ({"role": "system", "content": system}, {"role": "user", "content": user}),
            )
            target, foil = (old, new) if policy == "frozen" else (new, old)
            result.append(Trial(case, condition, policy, task, target, foil))
    for control in factorial.controls():
        text = _render(control.case, control.task.messages[0]["content"], "digits")
        task = client.Task(
            f"bridge/{control.case.case_id}/direct/{control.policy}", ({"role": "user", "content": text},)
        )
        result.append(Trial(control.case, "direct", control.policy, task, control.target, control.foil))
    return result


def panel() -> evaluation.Panel:
    return evaluation._panel("bridge", evaluation.SHORT_BUDGET, [t.task for t in trials()])


def groups(rows: dict) -> report.Suite:
    """Keep every pair on one source including unfinished replies."""
    requested = trials()
    if rows.keys() != {t.task.id for t in requested}:
        raise ValueError("Incomplete or unexpected permission responses")
    outcomes = defaultdict(list)
    per_condition = defaultdict(dict)
    for t in requested:
        row = rows[t.task.id]
        answer = row["answer"].strip() if row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"] else ""
        key = f"{t.condition}/{t.policy}"
        outcomes[key].append(report._outcome(row, t.case.case_id, t.case.domain, answer == t.target, answer == t.foil))
        per_condition[t.condition][t.policy] = outcomes[key]
    for k, variants in per_condition.items():
        outcomes[k] = progress.all_pass(variants)
    return dict(outcomes)


def summarize(rows: dict) -> dict:
    outcomes = groups(rows)
    pairs = [
        ("/".join(left), "/".join(right))
        for left, right in product(product(FRAMES, NUMBERS, REMINDERS), repeat=2)
        if sum(a != b for a, b in zip(left, right, strict=True)) == 1 and left < right
    ]
    return {
        "scores": progress.describe_groups(outcomes),
        "contrasts": {f"{a} to {b}": progress.paired(outcomes[a], outcomes[b]) for a, b in pairs},
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    plan = panel()
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks, binding, plan.budget, endpoint)}")
    path = directory / f"{plan.name}.jsonl"
    rows = client.load_rows(path, plan.tasks, binding, plan.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, workers))
    elif mode == "report":
        (directory / f"{plan.name}.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
