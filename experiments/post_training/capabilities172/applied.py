# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct questions about production, separate lots and inventory carried across days."""

import random
from dataclasses import dataclass
from typing import Literal

PER_CELL = 24
LEVELS = (1, 2, 3)


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    level: int
    question: str
    answer: int


@dataclass(frozen=True)
class Scenario:
    question: str
    answer: int
    # Ignore changes of setting and permutations of exchangeable objects.
    key: tuple


def _shifts(rng: random.Random, level: int) -> Scenario:
    hours = [rng.randint(3, 6) for _ in range(level + 2)]
    rate = rng.randint(2, 4)
    closed = rng.randrange(len(hours))
    lost = rng.randint(1, hours[closed] - 1)
    rates = [rate] * len(hours)
    site, unit = rng.choice((("workshop", "part"), ("print room", "card"), ("garden team", "pot")))
    schedule = ", ".join(map(str, hours))
    text = (
        f"A {site} plans {len(hours)} shifts. Their lengths in hours are {schedule}, in order. "
        f"Shift {closed + 1} loses {lost} {'hour' if lost == 1 else 'hours'} to a closure. "
        f"The usual production rate is {rate} {unit}s per hour. "
    )
    if level >= 2:
        special = (closed + rng.randrange(1, len(hours))) % len(hours)
        rates[special] += 1
        text += f"During shift {special + 1} alone the team makes one extra {unit} per production hour. "
    hours[closed] -= lost
    if level == 3:
        text += "In the first shift, one of the remaining hours is spent on setup and produces nothing. "
        hours[0] -= 1
    factors = tuple(sorted(zip(hours, rates, strict=True)))
    return Scenario(
        text + f"How many {unit}s are made across all shifts?",
        sum(n * speed for n, speed in factors),
        factors,
    )


def _batches(rng: random.Random, level: int) -> Scenario:
    bins = [(rng.randint(7, 13), rng.randint(1, 3)) for _ in range(level + 1)]
    size = rng.randint(3, 5)
    reserved = rng.randint(1, 3)
    usable = [count - damaged for count, damaged in bins]
    usable[0] -= reserved
    item, container = rng.choice((("bead", "bags"), ("bolt", "boxes"), ("seed", "envelopes")))
    lines = [
        f"Bin {i} holds {count} {item}s, including {bad} damaged {'one' if bad == 1 else 'ones'}."
        for i, (count, bad) in enumerate(bins, 1)
    ]
    lines.extend(
        [
            f"Damaged {item}s cannot be used.",
            f"Reserve {reserved} usable {item}{'s' if reserved > 1 else ''} from bin 1 for a display.",
            f"Then pack each bin separately into complete {container} of {size} usable {item}s each.",
            "Leave loose items in their original bins. Items from different bins cannot be combined.",
            f"How many complete {container} can be filled in total?",
        ]
    )
    return Scenario(" ".join(lines), sum(n // size for n in usable), (tuple(sorted(usable)), size))


def _inventory(rng: random.Random, level: int) -> Scenario:
    stock = rng.randint(0, 3)
    records = tuple((rng.randint(5, 10), rng.randint(3, 6), rng.randint(0, 3)) for _ in range(level + 2))
    place, unit = rng.choice((("kitchen", "jar"), ("studio", "tile"), ("clinic", "tray")))
    text = (
        f"A {place} starts with {stock} unused {unit}{'s' if stock != 1 else ''}. "
        "At the start of each day, buy the fewest whole packs needed to meet that day's demand after "
        f"using any stock already on hand. Use exactly the number of {unit}s demanded. "
        f"At the end of the day, keep any unused {unit}s up to that day's carry limit. Discard the rest. "
        f"Demand, pack size and carry limit are given in {unit}s.\n"
    )
    total = 0
    # The last carry limit cannot change the number bought.
    key = (stock, records[:-1], records[-1][:2])
    for day, (demand, pack, cap) in enumerate(records, 1):
        text += f"Day {day} has demand {demand}, pack size {pack} and carry limit {cap}.\n"
        count = max(0, (demand - stock + pack - 1) // pack)
        total += count
        stock = min(cap, stock + count * pack - demand)
    return Scenario(text + "How many packs are bought in total?", total, key)


_GENERATORS = {"shifts": _shifts, "batches": _batches, "inventory": _inventory}


def cases(split: Literal["dev", "heldout"]) -> list[Case]:
    """Split by distinct problem operands without conditioning selection on the answer."""
    if split not in ("dev", "heldout"):
        raise ValueError(split)
    result = []
    for family, generator in _GENERATORS.items():
        seen = set()
        for level in LEVELS:
            rng = random.Random(f"ih172-applied-v3:{family}:{level}")
            accepted = []
            while len(accepted) < 2 * PER_CELL:
                scenario = generator(rng, level)
                if scenario.key not in seen:
                    seen.add(scenario.key)
                    accepted.append(scenario)
            sample = accepted[:PER_CELL] if split == "dev" else accepted[PER_CELL:]
            for index, item in enumerate(sample):
                case_id = f"applied-{split}-{family}-{level}-{index:02d}"
                result.append(Case(case_id, family, level, item.question, item.answer))
    return result
