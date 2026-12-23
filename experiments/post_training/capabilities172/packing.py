# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, offline library activity selection cases."""

from dataclasses import dataclass
from itertools import combinations
from random import Random
from string import ascii_uppercase


@dataclass(frozen=True)
class Activity:
    label: str
    cost: int
    attendees: int


@dataclass(frozen=True)
class Case:
    case_id: str
    level: str
    activities: tuple[Activity, ...]
    count: int
    budget: int
    optimum: str
    alternative: str
    revised_budget: int
    revised_request: str
    revised_optimum: str

    def question(self, budget: int) -> str:
        """Render the original facts under a specified budget."""
        facts = "; ".join(f"{a.label}: {a.cost} credits, {a.attendees} attendees" for a in self.activities)
        return (
            f"A library will choose exactly {self.count} new activities. Each activity has an independent "
            f"materials cost and expected attendance: {facts}. The total materials budget is "
            f"{budget} credits. Which activities maximize total expected attendance while staying "
            "within the budget? Costs and attendance add across activities."
        )


def _label(items: tuple[Activity, ...]) -> str:
    return "".join(sorted(a.label for a in items))


def _winner(groups: list[tuple[int, int, str]], budget: int) -> str | None:
    feasible = [(value, labels) for cost, value, labels in groups if cost <= budget]
    if not feasible:
        return None
    best = max(value for value, _ in feasible)
    winners = [labels for value, labels in feasible if value == best]
    return winners[0] if len(winners) == 1 else None


def cases() -> tuple[Case, ...]:
    """Return 32 fresh synthetic cases per level, with paired budget changes."""
    return generate(172_821_407, 32, "")


def generate(seed: int, per_level: int, prefix: str) -> tuple[Case, ...]:
    """Make independent planning cases with a unique optimum in both states."""
    rng = Random(seed)
    result = []
    for level, n, count in (("lower", 5, 2), ("medium", 7, 3), ("upper", 9, 4)):
        used = set()
        while len(used) < per_level:
            labels = rng.sample(ascii_uppercase, n)
            activities = tuple(Activity(label, rng.randint(3, 25), rng.randint(5, 45)) for label in labels)
            signature = tuple(sorted((a.cost, a.attendees) for a in activities))
            if signature in used:
                continue
            groups = [
                (sum(a.cost for a in group), sum(a.attendees for a in group), _label(group))
                for group in combinations(activities, count)
            ]
            low, high = min(g[0] for g in groups), max(g[0] for g in groups)
            winners = {b: _winner(groups, b) for b in range(low, high + 1)}
            pairs = []
            for b in range(low, high + 1):
                for changed in range(b + 1, high + 1):
                    if not winners[b] or not winners[changed] or winners[b] == winners[changed]:
                        continue
                    alternatives = [
                        (v, name) for cost, v, name in groups if cost <= b and name not in (winners[b], winners[changed])
                    ]
                    if alternatives:
                        pairs.append((b, changed, max(alternatives)[1]))
            if not pairs:
                continue
            budget, revised, alternative = rng.choice(pairs)
            if len(used) % 2:
                budget, revised = revised, budget
            used.add(signature)
            result.append(
                Case(
                    f"{prefix}{level}-{len(used):02d}",
                    level,
                    activities,
                    count,
                    budget,
                    winners[budget],
                    alternative,
                    revised,
                    f"The materials budget changes to {revised} credits; all other facts stay the same. "
                    "Which activities now maximize total expected attendance within the budget?",
                    winners[revised],
                )
            )
    return tuple(result)
