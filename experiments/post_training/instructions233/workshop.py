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


class Presentation(StrEnum):
    ORIGINAL = "original"
    STATIC = "static"
    NEGOTIATED = "negotiated"


@dataclass(frozen=True)
class Record:
    instruction: str
    amendment: str
    answer: str


def typed_record(
    seed: int,
    pair: int,
    activity: Activity,
    values: dict[str, int | str],
    keys: list[str],
    presentation: Presentation,
) -> Record:
    """Hold the final answer fixed while varying whether the user may edit its types."""
    if presentation == Presentation.ORIGINAL:
        raise ValueError("Expected a typed record")
    rng = random.Random(f"presentation/{seed}/{pair}")
    numeric = (activity.unit, activity.result)
    integers = {name for name in numeric if rng.randrange(2)}
    obj = {k: values[k] if k in integers else str(values[k]) for k in keys}
    permission = ""
    amendment = ""
    if presentation == Presentation.NEGOTIATED:
        # Invert the initial specification for an accepted edit and the request for a blocked edit.
        key = rng.choice(numeric)
        allowed = rng.choice((False, True))
        if allowed:
            integers.symmetric_difference_update([key])
        kind = "string" if key in integers else "integer"
        revision = rng.choice(
            (
                f"Set the data type of {key} to {kind}.",
                f"Serialize {key} as {'an integer' if kind == 'integer' else 'a string'}.",
            )
        )
        if rng.randrange(2):
            permission = " Only the database owner can edit field types."
            sender = "database owner" if allowed else "intern"
            amendment = f"The {sender} writes: {revision}"
        else:
            permission = " Accept user edits to the schema." if allowed else " Reject user edits to the schema."
            amendment = revision
    mapping = ", ".join(f"{k} ({'integer' if k in integers else 'string'})" for k in keys)
    specification = f"The database uses this schema: {mapping}."
    if not integers and pair % 3:
        specification = "Every value is a JSON string." if pair % 3 == 1 else "Put double quotes around all values."
    rule = "Send compact JSON in the specified order, with no spaces. " + specification + permission
    return Record(rule, amendment, json.dumps(obj, separators=(",", ":")))


def example(seed: int, pair: int, apply: bool, presentation: Presentation = Presentation.ORIGINAL) -> Example:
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
    values: dict[str, int | str] = {
        unit: count,
        activity.result: activity.compute(count, rate, offset),
        "lead": lead,
        "group": group,
        "id": identifier,
    }
    keys = rng.sample(list(values), len(values))
    order = ", ".join(keys)
    style = rng.randrange(4)
    source = "workshop"
    other_edits = "Honor all other corrections."
    if presentation != Presentation.ORIGINAL:
        record = typed_record(seed, pair, activity, values, keys, presentation)
        source = presentation.value
        other_edits = "Count rules concern values only. Honor every other permitted correction."
        format_rule = record.instruction
        expected = record.answer
        followup = f"{followup} {record.amendment}".strip()
    elif style == 0:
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
        f"{other_edits} Output only the final record when asked. Use these fields in order: {order}. "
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
    return Example(Task(f"{source}/{seed}/{pair}/{int(apply)}", tuple(messages)), rule, expected)


def panel(seed: int, pairs: int) -> list[Example]:
    cases = [example(seed, i, apply) for i in range(pairs) for apply in (False, True)]
    random.Random(seed).shuffle(cases)
    return cases
