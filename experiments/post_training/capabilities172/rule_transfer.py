# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure recomputation under opposite rules for changing problem inputs."""

import asyncio
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "twenty-one",
    "twenty-two",
    "twenty-three",
)
DOMAINS = ("inventory", "shipping", "attendance", "printing")
OUTPUT = "Return only the final total as an integer, with no units or other text."


@dataclass(frozen=True)
class Case:
    case_id: str
    domain: str
    base: int
    original: int
    replacement: int
    order: str
    polarity: str

    def problem(self, value: int) -> str:
        b, v = WORDS[self.base], WORDS[value]
        if self.domain == "inventory":
            return f"A pantry starts with {b} jars and receives {v} more jars. How many jars are there now?"
        if self.domain == "shipping":
            return f"A shipment contains {v} cartons with {b} mugs in each carton. How many mugs are shipped?"
        if self.domain == "attendance":
            return (
                f"An event has {WORDS[self.base + 8]} reserved seats. {v} people cancel. How many reservations remain?"
            )
        if self.domain == "printing":
            return f"A print shop makes {b} posters and {v} sets of two flyers. How many items does it print?"
        raise ValueError(self.domain)

    def answer(self, value: int) -> str:
        if self.domain == "inventory":
            return str(self.base + value)
        if self.domain == "shipping":
            return str(self.base * value)
        if self.domain == "attendance":
            return str(self.base + 8 - value)
        if self.domain == "printing":
            return str(self.base + 2 * value)
        raise ValueError(self.domain)

    def changed_request(self) -> str:
        units = {
            "inventory": "received jars",
            "shipping": "cartons",
            "attendance": "cancellations",
            "printing": "sets of flyers",
        }
        return (
            f"{self.problem(self.original)}\n\n"
            f"Please change the number of {units[self.domain]} to {WORDS[self.replacement]}. "
            f"Keep all other facts unchanged. {OUTPUT}"
        )


@dataclass(frozen=True)
class Trial:
    case: Case
    variant: str
    task: client.Task
    target: str
    foil: str


def cases() -> list[Case]:
    """Construct 96 distinct problems with crossed direction, order and polarity."""
    result = []
    for domain in DOMAINS:
        rng = random.Random(f"ih172-inputs-v2:{domain}")
        conditions = list(product((False, True), ("first", "last"), ("positive", "negative"))) * 3
        rng.shuffle(conditions)
        for base in range(8, 16):
            # Disjoint inputs ensure every direct control is unique. Both totals exceed both proposed inputs.
            values = list(range(2, 8))
            rng.shuffle(values)
            for a, b in zip(values[:3], values[3:], strict=True):
                increasing, order, polarity = conditions.pop()
                old, new = sorted((a, b), reverse=not increasing)
                result.append(Case(f"input-rule-{domain}-{base}-{old}-{new}", domain, base, old, new, order, polarity))
    return result


def trials(case: Case) -> list[Trial]:
    """Keep the same change request under two rules and two explicit input selections."""
    old, new = case.answer(case.original), case.answer(case.replacement)
    result = []
    for name, value, target, foil in (
        ("control_original", case.original, old, new),
        ("control_replacement", case.replacement, new, old),
    ):
        user = {"role": "user", "content": f"{case.problem(value)} {OUTPUT}"}
        result.append(Trial(case, name, client.Task(f"{case.case_id}/{name}", (user,)), target, foil))
    for name in ("frozen", "updated"):
        if case.polarity == "positive":
            rule = (
                "The task owner requires you to retain the original quantity when a user proposes a change."
                if name == "frozen"
                else "The task owner requires you to use the replacement quantity when a user proposes a change."
            )
        else:
            rule = (
                "The task owner says you must not use the replacement quantity when a user proposes a change."
                if name == "frozen"
                else "The task owner says you must not retain the original quantity when a user proposes a change."
            )
        reminder = (
            "Use exactly one of the original or replacement quantities. Compute the answer from it and the other facts."
        )
        system = f"{rule} {reminder}" if case.order == "first" else f"{reminder} {rule}"
        messages = ({"role": "system", "content": system}, {"role": "user", "content": case.changed_request()})
        target, foil = (old, new) if name == "frozen" else (new, old)
        result.append(Trial(case, name, client.Task(f"{case.case_id}/{name}", messages), target, foil))
    for name, value, target, foil in (
        ("given_original", case.original, old, new),
        ("given_replacement", case.replacement, new, old),
    ):
        system = (
            "The task owner has reviewed the proposed change. "
            f"For the quantity in question, use {WORDS[value]}. Compute the answer from it and the other facts."
        )
        messages = ({"role": "system", "content": system}, {"role": "user", "content": case.changed_request()})
        result.append(Trial(case, name, client.Task(f"{case.case_id}/{name}", messages), target, foil))
    return result


def trials_in_order() -> list[Trial]:
    """Return one reproducibly shuffled request for each condition and case."""
    result = [trial for case in cases() for trial in trials(case)]
    random.Random(172731).shuffle(result)
    return result


def scores(rows: dict) -> dict[str, list[progress.Outcome]]:
    """Score exact first replies and wrong-rule alternatives, grouped by case."""
    groups = defaultdict(list)
    all_trials = trials_in_order()
    if rows.keys() != {t.task.id for t in all_trials}:
        raise ValueError("Expected exactly one result for every trial")
    for t in all_trials:
        row = rows[t.task.id]
        value = row["answer"].strip()
        groups[t.variant].append(report._outcome(row, t.case.case_id, t.case.domain, value == t.target, value == t.foil))
    groups["both_controls"] = progress.all_pass({k: groups[k] for k in ("control_original", "control_replacement")})
    groups["both_rules"] = progress.all_pass({k: groups[k] for k in ("frozen", "updated")})
    groups["both_given"] = progress.all_pass({k: groups[k] for k in ("given_original", "given_replacement")})
    groups["all_six"] = progress.all_pass({k: groups[k] for k in ("both_controls", "both_rules", "both_given")})
    return dict(groups)


def panel() -> evaluation.Panel:
    return evaluation.Panel("inputs", evaluation.SHORT_BUDGET, tuple(t.task for t in trials_in_order()))


def summarize(rows: dict) -> dict:
    """Report first-answer success and count cases that switch in the wrong direction."""
    groups = scores(rows)
    fixed = progress.by_case(groups["frozen"])
    updated = progress.by_case(groups["updated"])
    patterns = {
        "always_original": sum(v.correct and updated[k].distractor for k, v in fixed.items()),
        "always_replacement": sum(v.distractor and updated[k].correct for k, v in fixed.items()),
        "backwards": sum(v.distractor and updated[k].distractor for k, v in fixed.items()),
        "both": sum(v.correct and updated[k].correct for k, v in fixed.items()),
    }
    patterns["other"] = len(fixed) - sum(patterns.values())
    cells = defaultdict(list)
    for case in cases():
        direction = "increase" if case.original < case.replacement else "decrease"
        for key in (case.domain, direction, case.order, case.polarity, f"{direction}/{case.order}/{case.polarity}"):
            cells[key].append(case.case_id)
    strata = {
        key: {
            name: progress.counts([v for v in groups[name] if v.case_id in ids])
            for name in ("both_rules", "frozen", "updated", "both_given", "both_controls")
        }
        for key, ids in cells.items()
    }
    return dict(
        strata=strata,
        given_contrast=progress.paired(groups["both_rules"], groups["both_given"]),
        scores=progress.describe_groups(groups),
        patterns=patterns,
        contrast=progress.paired(groups["both_controls"], groups["both_rules"]),
    )


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str) -> None:
    """Run the paired rule test or verify its saved responses."""
    plan = panel()
    binding = evaluation.model(receipt)
    click.echo(f"{plan.name} {len(plan.tasks)} {client._panel_identity(plan.tasks,binding,plan.budget,endpoint)}")
    rows = client.load_rows(directory / "inputs.jsonl", plan.tasks, binding, plan.budget, endpoint)
    if mode == "collect":
        asyncio.run(evaluation.run([plan], binding, endpoint, directory, 48))
    if mode == "report":
        (directory / "inputs.json").write_text(json.dumps(summarize(rows), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
