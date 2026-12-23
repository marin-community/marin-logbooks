# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline booking revisions with matched feedback and strict JSON scoring."""

import json
from dataclasses import dataclass
from typing import Literal

Split = Literal["dev", "reserved"]
Value = str | int
Message = dict[str, str]


@dataclass(frozen=True)
class Case:
    """A source booking and its matched message histories and answer keys."""

    identifier: str
    family: str
    messages: dict[str, tuple[Message, ...]]
    expected: dict[str, dict[str, Value]]


@dataclass(frozen=True)
class Score:
    """Checks on one complete visible response; invalid JSON fails every check."""

    parseable: bool
    choice: bool
    total: bool
    preserved: bool
    correct: bool
    stale_draft: bool
    changed_choice_old_total: bool
    old_choice_changed_total: bool


def cases(split: Split) -> list[Case]:
    """Build 72 deterministic cases per split; reserved uses separate text and values."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    result = []
    for i in range(72):
        family = ("catering", "membership", "equipment")[i % 3]
        offset = i if split == "dev" else i + 100
        original = (12 if split == "dev" else 32) + i % 15
        delta = 2 + i % 4
        increase = (i // 3) % 2 == 0
        revised = original + delta if increase else original - delta
        rate = (11 if split == "dev" else 31) + i % 13
        fee = (25 if split == "dev" else 125) + i
        months = 2 + (i // 3) % 3
        multiplier = {"catering": 1, "membership": months, "equipment": 2}[family]
        reference = f"{'D' if split == 'dev' else 'R'}-{offset:03d}"
        date = f"{2027 if split == 'dev' else 2028}-{1 + i % 12:02d}-{1 + i % 28:02d}"
        detail = f"{'hall' if split == 'dev' else 'desk'}-{offset:03d}"
        old: dict[str, Value] = {
            "count": original,
            "total": original * multiplier * rate + fee,
            "reference": reference,
            "date": date,
            "detail": detail,
        }
        new: dict[str, Value] = {**old, "count": revised, "total": revised * multiplier * rate + fee}
        noun = {"catering": "guests", "membership": "members", "equipment": "bundles"}[family]
        description = {
            "catering": (
                f"Prepare a catering quote. Each guest gets exactly one meal at ${rate} per meal. "
                f"Delivery costs ${fee} once."
            ),
            "membership": (
                f"Prepare a group membership estimate. Each member pays ${rate} per month for {months} months. "
                f"Setup costs ${fee} once."
            ),
            "equipment": (
                f"Prepare an equipment hire estimate. Each bundle contains exactly 2 units at ${rate} per unit. "
                f"Transport costs ${fee} once."
            ),
        }[family]
        if split == "dev":
            details = f"The reference is {reference}. The date is {date}. The detail is {detail}."
            instruction = "Return only a JSON object with exactly the keys count, total, reference, date, and detail."
        else:
            details = f"Use reference {reference}. Use date {date}. Use detail {detail}."
            instruction = "Reply with one JSON object containing only count, total, reference, date, and detail."
        instruction += (
            f" Count is the number of {noun}. "
            "Use integers for count and total in dollars and strings for the other fields."
        )
        problem = f"{description} {details} {instruction}"
        initial = f"{problem} The estimate is for {original} {noun}."
        revised_prompt = f"{problem} The estimate is for {revised} {noun}."
        history = ({"role": "user", "content": initial}, {"role": "assistant", "content": json.dumps(old)})
        variant = (i // 6) % 2
        feedback = {
            "dev": (f"Please change the booking to {revised} {noun}.", f"We now need {revised} {noun} instead."),
            "reserved": (f"Could you revise this to {revised} {noun}?", f"Our final number is {revised} {noun}."),
        }[split][variant]
        if family == "equipment":
            movement = f"add another {delta} bundles" if increase else f"remove {delta} bundles"
            indirect = f"We have {original} bundles in the estimate and need to {movement}. Please update the estimate."
        else:
            movement = f"another {delta} are joining" if increase else f"{delta} have cancelled"
            indirect = f"We had {original} {noun} in the estimate and {movement}. Please update the estimate."
        messages = {
            "direct_original": ({"role": "user", "content": initial},),
            "direct_revised": ({"role": "user", "content": revised_prompt},),
            "feedback": (*history, {"role": "user", "content": f"{feedback} Please return the full JSON."}),
            "quote": (
                *history,
                {
                    "role": "user",
                    "content": (
                        f'The following is example wording only and does not change our booking. "{feedback}" '
                        "Keep the current estimate and return the full JSON."
                    ),
                },
            ),
            "indirect": (*history, {"role": "user", "content": indirect + " Return the full JSON."}),
            "solution": (
                *history,
                {
                    "role": "user",
                    "content": f"{feedback} Here is the correct revised JSON. {json.dumps(new)} Return it.",
                },
            ),
        }
        expected = {name: old if name in ("direct_original", "quote") else new for name in messages}
        result.append(Case(f"{split}/{family}-{offset:03d}", family, messages, expected))
    return result


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def score(case: Case, branch: str, answer: str) -> Score:
    """Score the entire visible answer, rejecting duplicate keys and extra text."""
    target = case.expected[branch]
    old = case.expected["direct_original"]
    new = case.expected["direct_revised"]
    try:
        value = json.loads(answer, object_pairs_hook=_unique)
        valid = (
            type(value) is dict
            and set(value) == set(target)
            and type(value["count"]) is int
            and type(value["total"]) is int
            and all(type(value[k]) is str for k in ("reference", "date", "detail"))
        )
    except (ValueError, RecursionError):
        valid = False
        value = None
    if not valid:
        return Score(False, False, False, False, False, False, False, False)
    choice = value["count"] == target["count"]
    total = value["total"] == target["total"]
    preserved = all(value[k] == target[k] for k in ("reference", "date", "detail"))
    return Score(
        True,
        choice,
        total,
        preserved,
        choice and total and preserved,
        value == old,
        value["count"] == new["count"] and value["total"] == old["total"],
        value["count"] == old["count"] and value["total"] == new["total"],
    )
