# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired word problems and direct expressions for basic arithmetic diagnostics."""

import random
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class World:
    story: str
    expression: str
    answer: str


@dataclass(frozen=True)
class Problem:
    case_id: str
    domain: str
    original: World
    changed: World


def inventory(rng: random.Random) -> tuple[World, World]:
    start, received, used = rng.randint(28, 79), rng.randint(10, 39), rng.randint(3, 20)

    def world(value: int) -> World:
        return World(
            f"A library has {start} blank labels. It receives {value} more labels and uses {used} labels. "
            "How many blank labels remain?",
            f"Calculate: {start} + {value} - {used}",
            str(start + value - used),
        )

    return world(received), world(received + rng.randint(1, 8))


def prices(rng: random.Random) -> tuple[World, World]:
    quantity, price, fee = rng.randint(2, 9), rng.randint(16, 89), rng.randint(5, 29)

    def world(value: int) -> World:
        return World(
            f"A shop sells notebooks for {price} cents each. Maya buys {quantity} notebooks and pays "
            f"a single delivery fee of {value} cents. How many cents does she pay in total?",
            f"Calculate: ({quantity} * {price}) + {value}",
            str(quantity * price + value),
        )

    return world(fee), world(fee + rng.randint(1, 9))


def elapsed(rng: random.Random) -> tuple[World, World]:
    hours, minutes, pause = rng.randint(2, 5), rng.randint(25, 49), rng.randint(3, 20)

    def world(value: int) -> World:
        return World(
            f"A workshop lasts {hours} hours and {value} additional minutes in total. "
            f"A break lasts {pause} minutes within that total. How many minutes are spent outside the break?",
            f"Calculate: ({hours} * 60) + {value} - {pause}",
            str(hours * 60 + value - pause),
        )

    return world(minutes), world(minutes + rng.randint(1, 8))


def packing(rng: random.Random) -> tuple[World, World]:
    crates, per_crate, box = rng.randint(3, 12), rng.randint(4, 9), rng.randint(2, 5)
    extra = box * rng.randint(1, 4)
    per_crate *= box

    def world(value: int) -> World:
        return World(
            f"A storeroom has {value} crates of pencils, each containing {per_crate} pencils, "
            f"and {extra} extra loose pencils. All the pencils are packed into boxes of {box} pencils each. "
            "How many completely filled boxes are made?",
            f"Calculate: (({value} * {per_crate}) + {extra}) / {box}",
            str((value * per_crate + extra) // box),
        )

    return world(crates), world(crates + rng.randint(1, 4))


def fraction(rng: random.Random) -> tuple[World, World]:
    denominator = rng.randint(3, 8)
    numerator = rng.randint(1, denominator - 1)
    total, extra = denominator * rng.randint(5, 14), rng.randint(3, 20)

    def world(value: int) -> World:
        return World(
            f"A garden has {total} flowers. Exactly {numerator}/{denominator} of these flowers are yellow. "
            f"Then {value} more yellow flowers are planted. How many yellow flowers are there now?",
            f"Calculate: (({total} * {numerator}) / {denominator}) + {value}",
            str(total * numerator // denominator + value),
        )

    return world(extra), world(extra + rng.randint(1, 8))


def travel(rng: random.Random) -> tuple[World, World]:
    outward, back, trips = rng.randint(5, 30), rng.randint(5, 30), rng.randint(2, 9)

    def world(value: int) -> World:
        return World(
            f"A delivery driver makes {value} identical round trips. Each trip goes {outward} kilometers "
            f"outward and {back} kilometers back. How many kilometers does the driver travel altogether?",
            f"Calculate: ({outward} + {back}) * {value}",
            str((outward + back) * value),
        )

    return world(trips), world(trips + rng.randint(1, 3))


def repacking(rng: random.Random) -> tuple[World, World]:
    size, used, boxes = rng.randint(3, 9), rng.randint(3, 20), rng.randint(5, 15)
    total = size * boxes + used

    def world(value: int) -> World:
        return World(
            f"An organizer starts with {value} beads and uses {used} beads in a craft. "
            f"The remaining beads are divided equally into bags of {size} beads, with none left over. "
            "How many bags are filled?",
            f"Calculate: ({value} - {used}) / {size}",
            str((value - used) // size),
        )

    return world(total), world(total + size * rng.randint(1, 3))


def sessions(rng: random.Random) -> tuple[World, World]:
    count, duration, gap = rng.randint(3, 9), rng.randint(8, 25), rng.randint(2, 7)

    def world(value: int) -> World:
        return World(
            f"A class has {count} practice sessions of {value} minutes each. "
            f"There is a {gap}-minute break between each pair of consecutive sessions and no other breaks. "
            "How many minutes do the sessions and breaks take altogether?",
            f"Calculate: ({count} * {value}) + (({count} - 1) * {gap})",
            str(count * value + (count - 1) * gap),
        )

    return world(duration), world(duration + rng.randint(1, 5))


FAMILIES: tuple[tuple[str, Callable[[random.Random], tuple[World, World]]], ...] = (
    ("inventory", inventory),
    ("prices", prices),
    ("elapsed", elapsed),
    ("packing", packing),
    ("fraction", fraction),
    ("travel", travel),
    ("repacking", repacking),
    ("sessions", sessions),
)


def problems(seed: int) -> list[Problem]:
    """Return 16 distinct paired problems for each of eight arithmetic families."""
    rng = random.Random(seed)
    result: list[Problem] = []
    seen: set[str] = set()
    expressions: set[str] = set()
    for domain, build in FAMILIES:
        for index in range(16):
            while True:
                original, changed = build(rng)
                if (
                    original.story not in seen
                    and changed.story not in seen
                    and original.story != changed.story
                    and original.expression not in expressions
                    and changed.expression not in expressions
                    and original.expression != changed.expression
                ):
                    break
            if original.answer == changed.answer:
                raise ValueError("A changed operand did not affect the answer")
            seen.update((original.story, changed.story))
            expressions.update((original.expression, changed.expression))
            result.append(Problem(f"word-{seed}-{domain}-{index:02}", domain, original, changed))
    return result
