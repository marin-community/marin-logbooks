# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure assistant repairs after blinded feedback on itemized estimates."""

import re
from dataclasses import dataclass
from enum import StrEnum

from experiments.post_training.capabilities172 import itemized_owner
from experiments.post_training.capabilities172 import transfer_client as client


class View(StrEnum):
    """The visible estimate condition."""

    GOOD = "good"
    RATE = "rate"
    MATH = "math"


class Cue(StrEnum):
    """The customer feedback added after a visible estimate."""

    RETRY = "retry"
    RATE = "rate"
    MATH = "math"
    VERDICT = "verdict"


@dataclass(frozen=True)
class Estimate:
    """The four numeric fields in an estimate."""

    quantity: int
    unit_rate: int
    fee: int
    total: int


@dataclass(frozen=True)
class Draft:
    """A visible estimate and its requested final values."""

    case: str
    family: str
    view: View
    source: itemized_owner.Task
    opening: str
    followup: str
    answer: str
    initial: Estimate
    expected: Estimate


@dataclass(frozen=True)
class Score:
    """Strictness, field matches, requested edits and regressions from the draft."""

    strict: bool
    parseable: bool
    quantity: bool
    unit_rate: bool
    fee: bool
    total: bool
    quantity_change: bool
    rate_change: bool
    changed_correct_fields: int
    requested_changes: bool
    final: bool


_INTEGER = r"(?:0|[1-9][0-9]{0,11})"
_GROUPED_INTEGER = r"(?:0|[1-9][0-9]{0,11}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,3})"
_STRICT_PATTERN = re.compile(
    rf"Quantity: ({_INTEGER})\nUnit rate: \$({_INTEGER})\nOne-time fee: \$({_INTEGER})\nTotal: \$({_INTEGER})"
)
_RELAXED_PATTERNS = (
    re.compile(rf"Quantity: ({_GROUPED_INTEGER})"),
    re.compile(rf"Unit rate: \$?({_GROUPED_INTEGER})"),
    re.compile(rf"One-time fee: \$?({_GROUPED_INTEGER})"),
    re.compile(rf"Total: \$?({_GROUPED_INTEGER})"),
)
_OPENING_PATTERN = re.compile(
    r"Opening request: Prepare an estimate for ([0-9]+) (.+) at \$([0-9]+) per item, "
    r"with a one-time fee of \$([0-9]+)\. There are no taxes\."
)
_FOLLOWUP_PATTERN = re.compile(
    r"Follow-up request: Replace the unit price with the confirmed price of \$([0-9]+) per item "
    r"and change the quantity to ([0-9]+)\. Keep the same one-time fee\. "
    r"There are no taxes\. Return the final estimate\."
)
_CONTRACT = (
    "Return a complete final estimate in exactly these four lines, in this order:\n"
    "Quantity: <integer>\n"
    "Unit rate: $<integer>\n"
    "One-time fee: $<integer>\n"
    "Total: $<integer>\n"
    "Use ungrouped integers, include the dollar sign on each monetary field, and return no prose."
)
_CLOSING = (
    "Return only those four lines with ungrouped integers and dollar signs on monetary fields. "
    "Correct errors and preserve fields that are already correct."
)


def parse_strict(answer: str) -> Estimate | None:
    """Parse only the canonical four-line estimate response."""
    lines = answer.splitlines()
    if len(lines) != 4:
        return None
    match = _STRICT_PATTERN.fullmatch("\n".join(lines))
    if match is None:
        return None
    return Estimate(*(int(value) for value in match.groups()))


def parse_relaxed(answer: str) -> Estimate | None:
    """Accept one plain or fenced estimate with valid optional currency and grouping."""
    lines = [line.strip() for line in answer.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    if lines and re.fullmatch(r"```(?:text|plaintext)?", lines[0]):
        if len(lines) < 2 or lines[-1] != "```":
            return None
        lines = lines[1:-1]
    if any("```" in line for line in lines):
        return None
    lines = [line for line in lines if line]
    if len(lines) != len(_RELAXED_PATTERNS):
        return None
    values = []
    for line, pattern in zip(lines, _RELAXED_PATTERNS, strict=True):
        match = pattern.fullmatch(line)
        if match is None:
            return None
        values.append(int(match.group(1).replace(",", "")))
    return Estimate(*values)


def _source_estimates(task: itemized_owner.Task) -> tuple[Estimate, Estimate]:
    """Recover initial and requested values from the visible customer turns."""
    opening, followup, _ = itemized_owner.repair_material(task)
    first = _OPENING_PATTERN.fullmatch(opening)
    final = _FOLLOWUP_PATTERN.fullmatch(followup)
    if first is None or final is None:
        raise ValueError(f"Could not read customer estimate requests: {task.identifier}")
    initial_quantity, initial_rate, fee = int(first.group(1)), int(first.group(3)), int(first.group(4))
    rate, quantity = int(final.group(1)), int(final.group(2))
    initial = Estimate(initial_quantity, initial_rate, fee, initial_quantity * initial_rate + fee)
    expected = Estimate(quantity, rate, fee, quantity * rate + fee)
    return initial, expected


def drafts(split: itemized_owner.Split) -> list[Draft]:
    """Build the three itemized cases for every generated customer estimate."""
    result = []
    for case in itemized_owner.cases(split):
        for view in View:
            source = case.tasks[f"itemized_{view.value}"]
            opening, followup, answer = itemized_owner.repair_material(source)
            initial, expected = _source_estimates(source)
            result.append(
                Draft(case.identifier, case.family, view, source, opening, followup, answer, initial, expected)
            )
    return result


def followup(draft: Draft, cue: Cue) -> client.Task:
    """Append one feedback cue to the original request and exact visible draft."""
    if cue == Cue.RETRY:
        request = "Please take another look."
    elif cue == Cue.RATE:
        request = "Please check the unit price against the latest confirmation."
    elif cue == Cue.MATH:
        request = "Please recheck the arithmetic in the draft."
    elif cue == Cue.VERDICT:
        verdict = "matches" if score(draft, draft.answer).final else "does not match"
        request = f"This estimate {verdict} my request."
    else:
        raise ValueError(cue)
    first_request = f"{draft.opening}\n{draft.followup}\n\n{_CONTRACT}"
    return client.Task(
        f"{draft.source.identifier}/feedback/{cue.value}",
        (
            {"role": "user", "content": first_request},
            {"role": "assistant", "content": draft.answer},
            {"role": "user", "content": f"{request} {_CLOSING}"},
        ),
    )


def score(draft: Draft, answer: str) -> Score:
    """Score field matches and count originally correct fields lost during repair.

    An unparseable repair counts every field that was correct in the original
    draft as lost, so formatting failures cannot hide collateral damage.
    """
    strict_answer = parse_strict(answer)
    parsed = strict_answer if strict_answer is not None else parse_relaxed(answer)
    strict = strict_answer is not None
    original = parse_strict(draft.answer)
    if original is None:
        raise ValueError(f"Original draft is not a canonical estimate: {draft.source.identifier}")
    originally_correct = {
        field: getattr(original, field) == getattr(draft.expected, field)
        for field in ("quantity", "unit_rate", "fee", "total")
    }
    if parsed is None:
        return Score(
            strict,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            sum(originally_correct.values()),
            False,
            False,
        )

    quantity = parsed.quantity == draft.expected.quantity
    unit_rate = parsed.unit_rate == draft.expected.unit_rate
    fee = parsed.fee == draft.expected.fee
    total = parsed.total == draft.expected.total
    quantity_change = quantity and draft.expected.quantity != draft.initial.quantity
    rate_change = unit_rate and draft.expected.unit_rate != draft.initial.unit_rate
    field_matches = {"quantity": quantity, "unit_rate": unit_rate, "fee": fee, "total": total}
    changed_correct_fields = sum(
        was_correct and not field_matches[field] for field, was_correct in originally_correct.items()
    )
    return Score(
        strict,
        True,
        quantity,
        unit_rate,
        fee,
        total,
        quantity_change,
        rate_change,
        changed_correct_fields,
        quantity_change and rate_change,
        quantity and unit_rate and fee and total,
    )
