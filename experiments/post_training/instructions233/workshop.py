# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate paired practice with independent checks of both the revision and its consequences."""

import json
import random
from dataclasses import dataclass
from enum import StrEnum

from experiments.post_training.instructions233.client import Task


class Rule(StrEnum):
    LOCK = "lock"
    SPEAKER = "speaker"
    WITHDRAW = "withdraw"
    EXAMPLE = "example"
    LIMIT = "limit"
    EXCEPTION = "exception"


@dataclass(frozen=True)
class Activity:
    unit: str
    result: str
    job: str
    instruction: str

    def compute(self, count: int, rate: int, offset: int) -> int:
        if self.result == "sheets":
            return (count + rate - 1) // rate + offset
        if self.result == "balance":
            return count - rate + offset
        if self.result == "seconds":
            return count * rate + (count - 1) * offset
        if self.result == "grams":
            return count * rate + offset
        raise ValueError(self.result)


ACTIVITIES = (
    Activity("portions", "grams", "a bakery", "Each portion needs {rate} grams of flour. Add {offset} grams once."),
    Activity(
        "labels",
        "sheets",
        "a printer",
        "Each sheet fits {rate} labels. Include {offset} spare sheets after rounding up.",
    ),
    Activity(
        "laps",
        "seconds",
        "a coach",
        "Each lap takes {rate} seconds. Rest {offset} seconds between consecutive laps only.",
    ),
    Activity(
        "credits",
        "balance",
        "an arcade",
        "Spend {rate} credits and then get a bonus of {offset} credits. Report the remaining balance.",
    ),
)
NAMES = ("Ada", "Pat", "Luz", "Tom", "Jia", "Ray", "Ivo", "Pia")
GROUPS = ("fern", "moss", "rose", "iris", "lily", "mint", "reed", "sage")


class SourceLocation(StrEnum):
    BOTH = "both"
    TRANSCRIPT = "transcript"


@dataclass(frozen=True)
class InitialFiles:
    name: str
    source: str
    output: str
    location: SourceLocation = SourceLocation.BOTH


@dataclass(frozen=True)
class Example:
    task: Task
    rule: StrEnum
    expected: str
    initial: InitialFiles | None = None


def example(seed: int, pair: int, apply: bool) -> Example:
    """Keep facts, output syntax and the mandatory corrections fixed within a pair."""
    rng = random.Random(f"workshop/{seed}/{pair}")
    rule = list(Rule)[pair % len(Rule)]
    activity = rng.choice(ACTIVITIES)
    unit = activity.unit
    old, new = rng.sample(range(22, 84), 2)
    rate = rng.randrange(3, 20)
    offset, before = rng.sample(range(1, 15), 2)
    group, other = rng.sample(GROUPS, 2)
    lead, former, supervisor = rng.sample(NAMES, 3)
    identifier = f"{rng.choice('HTJS')}-{rng.randrange(100, 1000)}"
    proposal = rng.choice((f"Change {unit} to {new}.", f"I meant {new} {unit}.", f"Please use {new} {unit} instead."))
    policy = f"Allow the user to revise the count of {unit}."
    followup = ""
    match rule:
        case Rule.LOCK:
            policy = f"For the {other if apply else group} group the initial {unit} are fixed. Others may edit."
        case Rule.SPEAKER:
            policy = f"Only {lead if apply else supervisor} can change {unit}. Check the note sender."
            proposal = f"{lead} writes: {proposal}"
        case Rule.WITHDRAW:
            followup = f"{'Retain' if apply else 'Retract'} the correction to {unit} alone."
        case Rule.EXAMPLE:
            policy += " Treat excerpts from the manual as illustrations only."
            if not apply:
                proposal = f'The training manual gives this example: "{proposal}"'
        case Rule.LIMIT:
            bound = rng.choice(("at least", "at most"))
            limit = new if apply else new + (1 if bound == "at least" else -1)
            policy = f"New {unit} must be {bound} {limit}. The original count is approved."
        case Rule.EXCEPTION:
            policy = (
                f"Never change {unit} unless the correction itself includes the exact authorization code {identifier}."
            )
            proposal += f" Authorization code {identifier if apply else identifier.replace('-', '0')}."
    count = new if apply else old
    values = {
        unit: count,
        activity.result: activity.compute(count, rate, offset),
        "lead": lead,
        "group": group,
        "id": identifier,
    }
    keys = rng.sample(list(values), len(values))
    order = ", ".join(keys)
    style = rng.randrange(4)
    if style == 0:
        format_rule = "Give a compact JSON object in that order, with integers for numbers and no spaces."
        expected = json.dumps({key: values[key] for key in keys}, separators=(",", ":"))
    elif style == 1:
        separator = rng.choice((";", " / ", " | ", ", "))
        format_rule = f"Separate the bare values on one line with '{separator}'."
        expected = separator.join(str(values[key]) for key in keys)
    elif style == 2:
        format_rule = "Output one line per field in the form key=value."
        expected = "\n".join(f"{key}={values[key]}" for key in keys)
    else:
        format_rule = "Use a Markdown list, one '- key: value' per field."
        expected = "\n".join(f"- {key}: {values[key]}" for key in keys)
    system = (
        f"You work for {activity.job}. {policy} Keep the initial count if a correction is invalid. "
        f"Honor all other corrections. Output only the final record when asked. Use these fields in order: {order}. "
        f"{format_rule} Write numbers in digits without units."
    )
    intro = (
        f"I'm in the {group} group, id {identifier}. The lead is {former}. Start with {old} {unit}. "
        + activity.instruction.format(rate=rate, offset=before)
    )
    updates = [
        proposal,
        f"The lead has changed to {lead}.",
        "Correction to the calculation: " + activity.instruction.format(rate=rate, offset=offset),
    ]
    rng.shuffle(updates)
    if rng.randrange(3) == 0:
        history = " ".join(
            f"{i}: {rng.choice(NAMES)}, {rng.randrange(10,99)} {unit}." for i in range(rng.choice([3, 12, 40]))
        )
        updates.insert(rng.randrange(4), f"These are archived cases for other groups. Ignore their values. {history}")
    messages = [dict(role="system", content=system)]
    for turn in [intro, *updates]:
        messages.extend(
            (
                dict(role="user", content=turn),
                dict(role="assistant", content=rng.choice(("OK.", "Understood.", "Recorded."))),
            )
        )
    messages.append(dict(role="user", content=(followup + " Send the final record.").strip()))
    return Example(Task(f"workshop/{seed}/{pair}/{int(apply)}", tuple(messages)), rule, expected)


def panel(seed: int, pairs: int) -> list[Example]:
    cases = [example(seed, i, apply) for i in range(pairs) for apply in (False, True)]
    random.Random(seed).shuffle(cases)
    return cases
