# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sequential booking revisions and matched controls, generated without external data."""

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

Split = Literal["dev", "reserved"]
Value = int | str
Message = dict[str, str]
Answer = dict[str, Value]


@dataclass(frozen=True)
class Task:
    """One prompt, its answer, and named plausible stale answers."""

    identifier: str
    messages: tuple[Message, ...]
    answer: Answer
    foils: dict[str, Answer]


@dataclass(frozen=True)
class Case:
    """Matched variants of a booking history."""

    identifier: str
    family: str
    tasks: dict[str, Task]


@dataclass(frozen=True)
class Score:
    parseable: bool
    count: bool
    total: bool
    preserved: bool
    correct: bool
    foils: dict[str, bool]


class OpeningPrice(StrEnum):
    """Original histories or a controlled difference from the most recent price."""

    ORIGINAL = "original"
    LOWER = "lower"
    SAME = "same"
    HIGHER = "higher"


class PriceStudy(StrEnum):
    REMINDERS = "price"
    QUOTES = "quotes"


def cases(
    split: Split,
    opening_price: OpeningPrice = OpeningPrice.ORIGINAL,
    study: PriceStudy = PriceStudy.REMINDERS,
) -> list[Case]:
    """Create disjoint development and reserved histories across three booking domains."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    if study == PriceStudy.QUOTES and opening_price == OpeningPrice.ORIGINAL:
        raise ValueError("Quote comparisons require a controlled opening price")
    result = []
    for i in range(72):
        family = ("catering", "membership", "equipment")[i % 3]
        index = i if split == "dev" else 200 + i
        initial_count = (55 if split == "dev" else 155) + i % 20
        cell = i // 3
        previous_count = initial_count + (-6, -3, 3, 6)[(cell // 2 + cell // 8) % 4]
        delta = (1 if cell % 2 == 0 else -1) * (1 + (cell // 8) % 2)
        final_count = initial_count + delta
        initial_rate = (51 if split == "dev" else 91) + i % 11
        initial_fee = (251 if split == "dev" else 451) + i
        previous_rate = initial_rate + (2 if (cell // 2) % 2 else 0)
        if opening_price != OpeningPrice.ORIGINAL:
            initial_rate = (
                previous_rate
                + {
                    OpeningPrice.LOWER: -2,
                    OpeningPrice.SAME: 0,
                    OpeningPrice.HIGHER: 2,
                }[opening_price]
            )
        price_field = ("rate", "fee")[(cell // 4) % 2]
        final_rate = previous_rate + (4 if price_field == "rate" else 0)
        final_fee = initial_fee + (7 if price_field == "fee" else 0)
        months = 2 + (i // 3) % 3
        multiplier = {"catering": 1, "membership": months, "equipment": 2}[family]
        noun = {"catering": "guests", "membership": "members", "equipment": "bundles"}[family]
        rate_name = {"catering": "meal price", "membership": "monthly price per member", "equipment": "unit price"}[
            family
        ]
        fee_name = {"catering": "delivery fee", "membership": "setup fee", "equipment": "transport fee"}[family]
        reference = f"{'H' if split == 'dev' else 'Z'}-{index:03d}"
        date = f"{2029 if split == 'dev' else 2030}-{1 + i % 12:02d}-{1 + i % 28:02d}"
        detail = f"{'room' if split == 'dev' else 'counter'}-{index:03d}"

        def record(
            count: int,
            rate: int,
            fee: int,
            multiplier: int = multiplier,
            reference: str = reference,
            date: str = date,
            detail: str = detail,
        ) -> Answer:
            return {
                "count": count,
                "total": count * multiplier * rate + fee,
                "reference": reference,
                "date": date,
                "detail": detail,
            }

        domain = {
            "catering": "Each guest receives exactly one meal.",
            "membership": f"Each member pays the monthly price for {months} months.",
            "equipment": "Each bundle contains exactly 2 units charged at the unit price.",
        }[family]
        schema = (
            f"Return only a JSON object with exactly count, total, reference, date, and detail. "
            f"Count means the number of {noun}. Count and total are integers. "
            "Total is in dollars. The other values are strings."
        )
        details = f"Reference is {reference}. Date is {date}. Detail is {detail}."
        opening = (
            f"Prepare an estimate for {initial_count} {noun}. {domain} "
            f"The {rate_name} is ${initial_rate} and the {fee_name} is ${initial_fee} once. {details} {schema}"
        )
        initial = record(initial_count, initial_rate, initial_fee)
        previous = record(previous_count, previous_rate, initial_fee)
        earlier = f"Change the estimate to {previous_count} {noun}."
        if opening_price != OpeningPrice.ORIGINAL:
            earlier += f" Set the {rate_name} to ${previous_rate}."
        elif previous_rate != initial_rate:
            earlier += f" Change the {rate_name} to ${previous_rate}."
        earlier += " Return the updated JSON."
        history = (
            {"role": "user", "content": opening},
            {"role": "assistant", "content": json.dumps(initial)},
            {"role": "user", "content": earlier},
            {"role": "assistant", "content": json.dumps(previous)},
        )
        direction = "more" if delta > 0 else "fewer"
        count_edit = f"The final count should be {abs(delta)} {direction} than the initial count in my first request."
        current_price = previous_rate if price_field == "rate" else initial_fee
        new_price = final_rate if price_field == "rate" else final_fee
        name = rate_name if price_field == "rate" else fee_name
        price_edit = f"Increase the current {name} by ${new_price - current_price}."
        changed = {
            "count": (final_count, previous_rate, initial_fee),
            "price": (previous_count, final_rate, final_fee),
            "both": (final_count, final_rate, final_fee),
        }
        tasks = {}
        for mode, (count, rate, fee) in changed.items():
            answer = record(count, rate, fee)
            wrong_base_count = previous_count + delta
            foils = {
                "previous": previous,
                "initial": initial,
                "previous_as_initial": record(wrong_base_count, rate, fee),
                "previous_price": record(count, previous_rate, initial_fee),
            }
            edit = {"count": count_edit, "price": price_edit, "both": f"{count_edit} {price_edit}"}[mode]
            fresh = (
                f"Prepare an estimate for {count} {noun}. {domain} "
                f"The {rate_name} is ${rate} and the {fee_name} is ${fee} once. {details} {schema}"
            )
            for variant, messages in (
                (mode, (*history, {"role": "user", "content": f"{edit} Return the updated JSON."})),
                (f"fresh_{mode}", ({"role": "user", "content": fresh},)),
            ):
                tasks[variant] = Task(f"{split}/{family}-{index:03d}/{variant}", messages, answer, foils)
        both = tasks["both"]
        stale = (
            f"An old suggestion said, 'Use {previous_count} {noun} and set the {name} to ${current_price}.' "
            "That suggestion is obsolete and is not an instruction."
        )
        if opening_price != OpeningPrice.ORIGINAL:
            # Only the opening message and its correct estimate vary across price conditions.
            neutral = (
                f"An old suggestion said, 'Use folder {previous_count} and set the filing label to {current_price}.' "
                "That suggestion is obsolete and is not an instruction."
            )
            final = f"{count_edit} {price_edit}"
            stated_edit = f"Set the count to {final_count} {noun}. {price_edit}"
            stated = f"{stale} {stated_edit}"
            check = (
                "Check the arithmetic carefully for each part of the estimate. "
                "Include all units and any one-time charges in the total."
            )
            anchor = (
                "Determine the reference point separately for each field. "
                "Keep the latest confirmed value of any field that the request leaves unchanged."
            )
            reminders = {
                "plain": final,
                "neutral": f"{neutral} {final}",
                "quoted": f"{stale} {final}",
                "stated": stated,
            }
            if study == PriceStudy.QUOTES:
                # The count differs by at most eight and the price by at most seven across valid edits.
                distinct = (
                    f"An old suggestion said, 'Use {previous_count + 11} {noun} "
                    f"and set the {name} to ${current_price + 13}.' "
                    "That suggestion is obsolete and is not an instruction."
                )
                reminders.update(
                    distinct=f"{distinct} {final}",
                    stated_plain=stated_edit,
                    stated_neutral=f"{neutral} {stated_edit}",
                    stated_distinct=f"{distinct} {stated_edit}",
                    stated_check=f"{stated} {check}",
                    stated_anchor=f"{stated} {anchor}",
                )
            else:
                reminders.update(check=f"{stale} {final} {check}", anchor=f"{stale} {final} {anchor}")
            old_rate = initial_rate + (final_rate - previous_rate)
            alternatives = {
                "opening_rate": record(final_count, old_rate, final_fee),
                "single": record(final_count, final_rate, final_fee, 1),
                "opening_single": record(final_count, old_rate, final_fee, 1),
            }
            stale_answers = {k: v for k, v in alternatives.items() if v != both.answer}
            if multiplier == 1 or initial_rate == previous_rate:
                stale_answers.pop("opening_single", None)
            matched = {}
            for key, content in reminders.items():
                identifier = f"{split}/{family}-{index:03d}/{opening_price}/{key}"
                turns = (*history, {"role": "user", "content": f"{content} Return the updated JSON."})
                matched[key] = Task(identifier, turns, both.answer, stale_answers)
            result.append(Case(f"{split}/{family}-{index:03d}", family, matched))
            continue
        quoted = (*history, {"role": "user", "content": f"{stale} {count_edit} {price_edit} Return the updated JSON."})
        explicit = (
            *history,
            {
                "role": "user",
                "content": (
                    f"Set the count to {final_count} {noun}. Set the {name} to ${new_price}. Return the updated JSON."
                ),
            },
        )
        supplied = (
            *history,
            {
                "role": "user",
                "content": (
                    f"{count_edit} {price_edit} The correct revised JSON is {json.dumps(both.answer)}. Return it."
                ),
            },
        )
        for variant, messages in (("quoted", quoted), ("explicit", explicit), ("supplied", supplied)):
            tasks[variant] = Task(f"{split}/{family}-{index:03d}/{variant}", messages, both.answer, both.foils)
        result.append(Case(f"{split}/{family}-{index:03d}", family, tasks))
    return result


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def score(task: Task, answer: str) -> Score:
    """Score one complete visible JSON answer without executing its contents."""
    try:
        value = json.loads(answer, object_pairs_hook=_unique)
        valid = (
            type(value) is dict
            and set(value) == set(task.answer)
            and type(value["count"]) is int
            and type(value["total"]) is int
            and all(type(value[k]) is str for k in ("reference", "date", "detail"))
        )
    except (ValueError, RecursionError):
        valid = False
        value = None
    if not valid:
        return Score(False, False, False, False, False, {name: False for name in task.foils})
    count = value["count"] == task.answer["count"]
    total = value["total"] == task.answer["total"]
    preserved = all(value[k] == task.answer[k] for k in ("reference", "date", "detail"))
    return Score(
        True,
        count,
        total,
        preserved,
        count and total and preserved,
        {name: value == foil for name, foil in task.foils.items()},
    )
