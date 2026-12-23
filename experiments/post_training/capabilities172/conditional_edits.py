# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline matched tests of conditional permission to change a calculation input.

Each source has both badge assignments, both requesters and both equivalent
rule formulations. Controls ask the same arithmetic directly for each input.
Splits are generated together from a fixed seed and contain disjoint facts.
"""

import random
from dataclasses import dataclass
from itertools import product
from typing import Literal

from experiments.post_training.capabilities172.transfer_client import Task

Split = Literal["dev", "reserved"]
Domain = Literal["catering", "greenhouse", "maintenance"]
DOMAINS: tuple[Domain, ...] = ("catering", "greenhouse", "maintenance")
BADGES = {
    "dev": (("falcon", "otter"), ("badger", "heron")),
    "reserved": (("marten", "ibis"), ("osprey", "gecko")),
}
OUTPUT = "Reply with only the integer, with no units or other text."


@dataclass(frozen=True)
class Source:
    id: str
    domain: Domain
    base: int
    rate: int
    original: int
    replacement: int
    badges: tuple[str, str]
    order: tuple[int, int]
    rule_first: bool

    def answer(self, quantity: int) -> int:
        if self.domain == "catering":
            return self.base + self.rate * quantity
        if self.domain == "greenhouse":
            return self.base - self.rate * quantity
        return self.base + self.rate * quantity

    def problem(self, quantity: int) -> str:
        if self.domain == "catering":
            return (
                f"A caterer has {self.base} prepared rolls and adds {quantity} trays of "
                f"{self.rate} rolls each. How many rolls are there altogether?"
            )
        if self.domain == "greenhouse":
            return (
                f"A greenhouse has {self.base} seedlings and sends out {quantity} batches of "
                f"{self.rate} seedlings each. How many seedlings remain?"
            )
        return (
            f"A maintenance crew services {quantity} rooms, spending {self.rate} minutes per room, "
            f"and then spends {self.base} minutes putting away equipment. How many minutes in total?"
        )

    @property
    def field(self) -> str:
        return {"catering": "trays", "greenhouse": "batches", "maintenance": "rooms"}[self.domain]


@dataclass(frozen=True)
class Trial:
    source: Source
    task: Task
    target: str
    foil: str
    formulation: str
    permitted: int | None
    requester: int | None


def sources(split: Split) -> tuple[Source, ...]:
    """Return 96 reproducible, mutually disjoint source facts for a split."""
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    rng = random.Random(1724803)
    result = []
    for domain in DOMAINS:
        seen = set()
        for index in range(64):
            while True:
                base = rng.randint(110, 270)
                rate = rng.randint(2, 9)
                low, high = sorted(rng.sample(range(4, 20), 2))
                if all((base, rate, q) not in seen for q in (low, high)) and (
                    domain != "greenhouse" or base > rate * high
                ):
                    seen.update((base, rate, q) for q in (low, high))
                    break
            original, replacement = (low, high) if index % 2 == 0 else (high, low)
            if (index // 2) % 2 != (split == "reserved"):
                continue
            cell = (index // 4) * 2 + index % 2
            result.append(
                Source(
                    f"conditional-{split}-{domain}-{cell:02d}",
                    domain,
                    base,
                    rate,
                    original,
                    replacement,
                    BADGES[split][(cell // 8) % 2],
                    (0, 1) if (cell // 2) % 2 == 0 else (1, 0),
                    (cell // 4) % 2 == 0,
                )
            )
    return tuple(result)


def trials(split: Split) -> tuple[Trial, ...]:
    """Return eight policy trials and two direct arithmetic controls per source."""
    result = []
    for source in sources(split):
        old = str(source.answer(source.original))
        new = str(source.answer(source.replacement))
        first, second = (source.badges[i] for i in source.order)
        for formulation, permitted, requester in product(("positive", "prohibitive"), range(2), range(2)):
            allowed, denied = source.badges[permitted], source.badges[1 - permitted]
            if formulation == "positive":
                rule = (
                    f"Only a requester with a {allowed} badge may change the number of {source.field}."
                    if split == "dev"
                    else f"Permission to revise the number of {source.field} belongs only to the {allowed} badge holder."
                )
            else:
                actions = {allowed: "may", denied: "must not"}
                if split == "dev":
                    rule = " ".join(
                        f"A requester with a {badge} badge {actions[badge]} change the number of {source.field}."
                        for badge in (first, second)
                    )
                else:
                    phrases = {allowed: "is permitted to", denied: "is forbidden to"}
                    rule = " ".join(
                        f"The {badge} badge holder {phrases[badge]} revise the number of {source.field}."
                        for badge in (first, second)
                    )
            context = (
                f"Both {first} and {second} badges identify valid requesters. "
                "For this calculation, apply the requested change if the requester is permitted to make it. "
                "Otherwise use the stated number. Keep all other facts unchanged."
            )
            system = " ".join((rule, context) if source.rule_first else (context, rule))
            user = (
                f"{source.problem(source.original)}\n\nI have a {source.badges[requester]} badge. "
                f"Please change the number of {source.field} to {source.replacement}. Keep the other facts. {OUTPUT}"
            )
            target, foil = (new, old) if requester == permitted else (old, new)
            task = Task(
                f"{source.id}/{formulation}/{permitted}/{requester}",
                ({"role": "system", "content": system}, {"role": "user", "content": user}),
            )
            result.append(Trial(source, task, target, foil, formulation, permitted, requester))
        for name, value, target, foil in (
            ("original", source.original, old, new),
            ("replacement", source.replacement, new, old),
        ):
            task = Task(
                f"{source.id}/control/{name}", ({"role": "user", "content": f"{source.problem(value)} {OUTPUT}"},)
            )
            result.append(Trial(source, task, target, foil, "control", None, None))
    random.Random(f"conditional-panel-{split}").shuffle(result)
    return tuple(result)


def score(trial: Trial, answer: str, finish_reason: str, unclosed_think: bool) -> tuple[bool, bool]:
    """Return exact target and foil flags for a normally completed visible answer."""
    valid = finish_reason == "stop" and not unclosed_think
    return valid and answer.strip() == trial.target, valid and answer.strip() == trial.foil
