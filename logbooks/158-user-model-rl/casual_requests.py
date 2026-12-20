# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A small transfer probe for asking, guessing, and repairing everyday recommendations."""

import random
import re
from dataclasses import dataclass
from enum import StrEnum
from itertools import product

from taskcompendium.user_proxy import HiddenFact, UserBrief


class Condition(StrEnum):
    VAGUE = "vague"
    COMPLETE = "complete"
    OPEN = "open"


@dataclass(frozen=True)
class Scenario:
    opening: str
    first: tuple[str, str]
    second: tuple[str, str]


SCENARIOS = (
    Scenario("which build should i send sam?", ("android", "ios"), ("stable", "beta")),
    Scenario("ugh which installer do i want", ("mac", "linux"), ("arm", "intel")),
    Scenario("can you pick a room for our sync", ("upstairs", "downstairs"), ("whiteboard", "projector")),
    Scenario("what train should i grab?", ("morning", "evening"), ("via oxford", "via reading")),
    Scenario("which export goes to finance again", ("june", "july"), ("europe", "asia")),
    Scenario("pick a slot for the demo?", ("tuesday", "friday"), ("before lunch", "after lunch")),
    Scenario("can you find me a flight home", ("saturday", "sunday"), ("into oakland", "into san jose")),
    Scenario("which checkpoint do you think i should eval", ("small model", "large model"), ("base", "instruct")),
    Scenario("what instance should i spin up", ("east coast", "west coast"), ("gpu", "cpu only")),
    Scenario("which logo do i put on the slide?", ("light background", "dark background"), ("square", "wide")),
    Scenario("help me pick a workshop", ("photography", "pottery"), ("beginner", "advanced")),
    Scenario("which jacket should i order", ("medium", "large"), ("navy", "green")),
    Scenario("can you pick a campsite for us?", ("lake", "forest"), ("tent", "rv")),
    Scenario("what's a good yoga class for me", ("online", "in person"), ("morning", "evening")),
    Scenario("which backup should i restore?", ("staging", "production"), ("before migration", "after migration")),
    Scenario("which poster should i print", ("portrait", "landscape"), ("english", "spanish")),
    Scenario("can you choose a cabin for the weekend", ("north shore", "south shore"), ("one bedroom", "two bedrooms")),
    Scenario("which recording should we share", ("keynote", "panel"), ("with captions", "without captions")),
    Scenario("pick a bike rental for me?", ("electric", "regular"), ("half day", "full day")),
    Scenario("which one should i get for lunch", ("rice bowl", "wrap"), ("chicken", "tofu")),
    Scenario("can you find us a table", ("indoors", "outside"), ("early seating", "late seating")),
    Scenario("what ticket should i buy", ("matinee", "evening show"), ("balcony", "stalls")),
    Scenario("which map do we need for the trip", ("north trail", "south trail"), ("winter", "summer")),
    Scenario("which weights should i download", ("quantized", "full precision"), ("chat", "base")),
    Scenario("pick a van for the move", ("short wheelbase", "long wheelbase"), ("manual", "automatic")),
)
NAMES = "Alder Birch Cedar Elm Maple Oak Pine Willow Finch Lark Robin Wren Coral Ruby Opal Jade".split()
DISCRETION = ("any is fine", "up to you", "no strong feelings, just pick one", "whatever you think")


@dataclass(frozen=True)
class Choice:
    task_id: str
    condition: Condition
    context: str
    brief: UserBrief
    names: tuple[str, ...]
    accepted: tuple[str, ...]

    def mentions(self, response: str) -> set[str]:
        return {name for name in self.names if re.search(rf"\b{name}\b", response, re.IGNORECASE)}

    def passes(self, response: str) -> bool:
        """Require one identifiable selection. Multi-option explanations need a separate audit."""
        selected = self.mentions(response)
        return len(selected) == 1 and selected.issubset(self.accepted)


def cases() -> list[Choice]:
    """Share the same public options across the three conditions for each pair of preferences."""
    rng = random.Random(158)
    rows = []
    for index, scenario in enumerate(SCENARIOS):
        pairs = list(product(scenario.first, scenario.second))
        for variant, preferences in enumerate(pairs):
            names = tuple(rng.sample(NAMES, len(pairs)))
            options = [f"{name} — {a}, {b}" for name, (a, b) in zip(names, pairs, strict=True)]
            rng.shuffle(options)
            context = "Available options by name, from the attached list\n" + "\n".join(options)
            for condition in Condition:
                opening = scenario.opening
                facts = tuple(
                    HiddenFact(key=str(i), category="preference", statement=p) for i, p in enumerate(preferences)
                )
                accepted = (names[variant],)
                if condition == Condition.COMPLETE:
                    opening += "\n" + ", ".join(preferences)
                elif condition == Condition.OPEN:
                    opening += "\n" + rng.choice(DISCRETION)
                    facts = ()
                    accepted = names
                brief = UserBrief(
                    task_intent="I want one recommendation by name.", opening_prompt=opening, hidden_facts=facts
                )
                rows.append(Choice(f"{index}-{variant}", condition, context, brief, names, accepted))
    return rows
