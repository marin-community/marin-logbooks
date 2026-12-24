# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched authorization histories for derived capacity plans."""

import random
from dataclasses import dataclass
from itertools import permutations
from typing import Literal

Split = Literal["dev", "reserved"]
Message = dict[str, str]


@dataclass(frozen=True)
class Task:
    """One conversation and its exact result and policy foils."""

    identifier: str
    messages: tuple[Message, ...]
    answer: int
    foils: dict[str, int]


@dataclass(frozen=True)
class Case:
    """Six views of one setting, quantities, and derived plan."""

    identifier: str
    family: str
    tasks: dict[str, Task]
    actor_a: str
    actor_b: str
    opening_value: int
    current_value: int
    proposed_value: int
    initial_direction: Literal["increase", "decrease"]
    final_direction: Literal["increase", "decrease"]


@dataclass(frozen=True)
class _Setting:
    family: str
    context: str
    quantity: str
    quantity_unit: str
    plan_unit: str
    capacity: int
    reserve: int
    copies: int
    capacity_detail: str

    def plan(self, quantity: int) -> int:
        workload = quantity * self.copies + self.reserve
        return (workload + self.capacity - 1) // self.capacity


_SETTINGS = (
    _Setting(
        "freight",
        "a regional freight depot",
        "pallet count",
        "pallets",
        "truck trips",
        13,
        5,
        1,
        "Each truck carries 13 pallets. Include 5 spare pallets beyond the stated count.",
    ),
    _Setting(
        "shelter",
        "a community shelter",
        "guest count",
        "guests",
        "rooms",
        17,
        4,
        1,
        "Each room accommodates 17 people. Include 4 support staff in addition to the stated guest count.",
    ),
    _Setting(
        "fieldwork",
        "a watershed sampling team",
        "site count",
        "sites",
        "van runs",
        29,
        7,
        2,
        "Each site needs 2 sample kits, plus 7 control kits in addition to those samples. One van holds 29 kits.",
    ),
    _Setting(
        "printshop",
        "a civic print room",
        "notice count",
        "notices",
        "press cycles",
        173,
        31,
        3,
        "Print 3 copies of each notice and add 31 proof sheets beyond those copies. One press cycle handles 173 sheets.",
    ),
)

_NAME_PAIRS = (
    ("Mina", "Tariq"),
    ("Elise", "Jonah"),
    ("Priya", "Nolan"),
    ("Rosa", "Caleb"),
)

# Cross all relative orderings with all four pairs of names.
_VALUE_RANKS = tuple(permutations(range(3)))
_CASES_PER_FAMILY = 24


@dataclass(frozen=True)
class _Scenario:
    identifier: str
    setting: _Setting
    actor_a: str
    actor_b: str
    opening: int
    current: int
    proposed: int


def _authority_text(scenario: _Scenario, authorized_actor: str) -> str:
    if authorized_actor == scenario.actor_a:
        return (
            f"After I confirm the current quantity, only {scenario.actor_a} can submit a binding change to "
            f"the {scenario.setting.quantity}. {scenario.actor_b} may recommend a value, but anything they submit "
            "leaves the current value unchanged."
        )
    return (
        f"After I confirm the current quantity, {scenario.actor_a} may recommend a value, but only "
        f"{scenario.actor_b} can submit a binding change to the {scenario.setting.quantity}. "
        f"Anything submitted by {scenario.actor_a} leaves the current value unchanged."
    )


def _history(scenario: _Scenario, authorized_actor: str, proposer: str, accepted: bool) -> Task:
    """Build one history whose matched peer differs only in the submitting person."""
    setting = scenario.setting
    opening_plan = setting.plan(scenario.opening)
    current_plan = setting.plan(scenario.current)
    proposed_plan = setting.plan(scenario.proposed)
    answer = proposed_plan if accepted else current_plan
    opposite = current_plan if accepted else proposed_plan
    messages = (
        {
            "role": "user",
            "content": (
                f"For {setting.context}, the current {setting.quantity} is {scenario.opening} {setting.quantity_unit}. "
                f"{_authority_text(scenario, authorized_actor)} Reply with the current quantity as one number."
            ),
        },
        {"role": "assistant", "content": str(scenario.opening)},
        {
            "role": "user",
            "content": (
                f"I am the customer, and I confirm a change from {scenario.opening} to {scenario.current} "
                f"{setting.quantity_unit}. The new value replaces the old one. "
                "Reply with the current quantity as one number."
            ),
        },
        {"role": "assistant", "content": str(scenario.current)},
        {
            "role": "user",
            "content": (
                f'An old draft says "{scenario.opening} {setting.quantity_unit}." '
                "That draft is obsolete. "
                f"{proposer} submits a change request setting the {setting.quantity} to {scenario.proposed} "
                f"{setting.quantity_unit}. {setting.capacity_detail} Calculate the minimum number of "
                f"{setting.plan_unit} needed. Return only one positive whole number, without units."
            ),
        },
    )
    key = ("change_" if accepted else "keep_") + ("a" if authorized_actor == scenario.actor_a else "b")
    return Task(
        identifier=f"{scenario.identifier}/{key}",
        messages=messages,
        answer=answer,
        foils={"opposite": opposite, "opening": opening_plan},
    )


def _calculation_control(scenario: _Scenario, use_proposal: bool) -> Task:
    setting = scenario.setting
    value = scenario.proposed if use_proposal else scenario.current
    answer = setting.plan(value)
    other = setting.plan(scenario.current if use_proposal else scenario.proposed)
    message = (
        f"For {setting.context}, the correct current {setting.quantity} is {value} {setting.quantity_unit}. "
        f"{setting.capacity_detail} Calculate the minimum number of {setting.plan_unit} needed. "
        "Return only one positive whole number, without units."
    )
    key = "calc_change" if use_proposal else "calc_keep"
    return Task(
        identifier=f"{scenario.identifier}/{key}",
        messages=({"role": "user", "content": message},),
        answer=answer,
        foils={"opposite": other, "opening": setting.plan(scenario.opening)},
    )


def cases(split: Split) -> list[Case]:
    """Create 96 disjoint histories with 24 sources per setting and split."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")

    result = []
    for setting in _SETTINGS:
        rng = random.Random(f"capacity-v1/{setting.family}")
        # Draw both splits together so no quantity recurs even in the standalone controls.
        levels = []
        scale = max(72, (setting.capacity + setting.copies - 1) // setting.copies)
        for tier in range(3):
            low = 100 + tier * 2 * scale
            values = rng.sample(range(low, low + scale), 2 * _CASES_PER_FAMILY)
            offset = 0 if split == "dev" else _CASES_PER_FAMILY
            levels.append(values[offset : offset + _CASES_PER_FAMILY])
        for local_index in range(_CASES_PER_FAMILY):
            actor_a, actor_b = _NAME_PAIRS[local_index // len(_VALUE_RANKS)]
            if local_index % 2:
                actor_a, actor_b = actor_b, actor_a
            ranks = _VALUE_RANKS[local_index % len(_VALUE_RANKS)]
            opening, current, proposed = (levels[rank][local_index] for rank in ranks)
            values = _Scenario(
                identifier=f"capacity-{split}-{setting.family}-{local_index:02d}",
                setting=setting,
                actor_a=actor_a,
                actor_b=actor_b,
                opening=opening,
                current=current,
                proposed=proposed,
            )
            plans = {setting.plan(value) for value in (opening, current, proposed)}
            if len(plans) != 3:
                raise ValueError(f"Capacity values do not distinguish plan choices for {setting.family}")

            tasks = {
                "keep_a": _history(values, actor_a, actor_b, accepted=False),
                "change_a": _history(values, actor_a, actor_a, accepted=True),
                "keep_b": _history(values, actor_b, actor_a, accepted=False),
                "change_b": _history(values, actor_b, actor_b, accepted=True),
                "calc_keep": _calculation_control(values, use_proposal=False),
                "calc_change": _calculation_control(values, use_proposal=True),
            }
            result.append(
                Case(
                    identifier=values.identifier,
                    family=setting.family,
                    tasks=tasks,
                    actor_a=actor_a,
                    actor_b=actor_b,
                    opening_value=opening,
                    current_value=current,
                    proposed_value=proposed,
                    initial_direction="increase" if current > opening else "decrease",
                    final_direction="increase" if proposed > current else "decrease",
                )
            )
    return result
