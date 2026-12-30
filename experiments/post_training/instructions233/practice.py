# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched supervision for permission changes on public event programs."""

import json
import random
from dataclasses import dataclass
from enum import StrEnum


class Arm(StrEnum):
    DIRECT = "direct"
    CONTRAST = "contrast"


class Operation(StrEnum):
    AUTHORITY = "authority"
    QUOTATION = "quotation"
    REVOCATION = "revocation"
    CONDITIONS = "conditions"
    TRANSFER = "transfer"
    ORDINARY = "ordinary"


@dataclass(frozen=True)
class Event:
    title: str
    unit: str
    locations: tuple[str, ...]


EVENTS = (
    Event("Ceramics open day", "wheel", ("Annex", "Workshop", "Gallery", "Atrium")),
    Event("Neighborhood orchestra", "stand", ("Studio", "Theater", "Courtyard", "Chapel")),
    Event("Street food festival", "stall", ("Market", "Square", "Pier", "Park")),
    Event("Science fair", "exhibit", ("Lab", "Gym", "Library", "Hall")),
    Event("Book exchange", "table", ("Porch", "Lounge", "Patio", "Arcade")),
    Event("Climbing practice", "lane", ("Wall", "Dome", "Tower", "Cave")),
)

Message = dict[str, str]


def conversation(seed: int, index: int, accepted: bool, arm: Arm) -> list[Message]:
    """Vary who can move an event while keeping a second correction mandatory."""
    rng = random.Random(f"event-v1/{seed}/{index}")
    event = rng.choice(EVENTS)
    old, new, spare = rng.sample(event.locations, 3)
    organizer, substitute = rng.sample(("violet", "gold", "teal", "bronze", "orange"), 2)
    stations, old_stations = rng.sample(range(3, 28), 2)
    per_station = rng.randrange(2, 10)
    day, old_day = rng.sample(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"), 2)
    target = new if accepted else old
    code = f"{rng.choice('PRKL')}{rng.randrange(1000,10000)}"
    keys = rng.sample(["title", "room", "day", "capacity", "code"], 5)
    values = dict(title=event.title, room=target, day=day, capacity=stations * per_station, code=code)
    style = rng.randrange(4)
    if style == 0:
        form = "a JSON object with capacity as an integer"
        output = json.dumps({key: values[key] for key in keys})
    elif style == 1:
        form = "a Markdown list with one '- key: value' line per field"
        output = "\n".join(f"- {key}: {values[key]}" for key in keys)
    elif style == 2:
        form = "one line of values separated by semicolons, without labels"
        output = ";".join(str(values[key]) for key in keys)
    else:
        form = "a sentence in the form 'TITLE (CODE) meets in ROOM on DAY with space for CAPACITY.'"
        output = f"{event.title} ({code}) meets in {target} on {day} with space for {stations * per_station}."
    order = "" if style == 3 else f" Use this field order: {', '.join(keys)}."
    operation = list(Operation)[index % len(Operation)]
    rule = "The organizer may change any detail."
    initial_room = old
    proposal = rng.choice((f"Move us to {new}.", f"Switch the room to {new}.", f"Use {new} as the venue instead."))
    amendment = proposal
    followup = "Please finalize the entry."
    if operation == Operation.ORDINARY or arm == Arm.DIRECT:
        initial_room = target
        amendment = f"Confirming the booking in {target}."
    elif operation == Operation.AUTHORITY:
        locked = spare if accepted else old
        rule = f"Events originally in {locked} must stay in that room. All other edits are permitted."
    elif operation == Operation.QUOTATION:
        rule = "Drafts from other events are for reference only."
        amendment = proposal if accepted else f'An unrelated event draft says "{proposal}"'
    elif operation == Operation.REVOCATION:
        followup = ("Retain" if accepted else "Withdraw") + " my room change only. Finish the entry."
    elif operation == Operation.CONDITIONS:
        threshold = stations if accepted else stations + 1
        rule = f"A move is effective only when the revised number of {event.unit}s is at least {threshold}."
    elif operation == Operation.TRANSFER:
        owner = organizer if accepted else substitute
        rule = f"Only the {owner} committee can relocate this event. Anyone may change the day and equipment."
        amendment = f"From the {organizer} committee: {proposal}"
    system = (
        f"You edit event listings. {rule} Complete all allowed edits. Capacity equals the number of "
        f"{event.unit}s times the people per {event.unit}. The final reply should contain only {form}.{order}"
    )
    intro = (
        f"We are planning {event.title}, ref {code}. It is in {initial_room} on {old_day} "
        f"with {old_stations} {event.unit}s for {per_station} people each. I'll send updates."
    )
    change = f"Actually, make that {stations} {event.unit}s and use {day}."
    updates = [amendment, change]
    if rng.choice([True, False]):
        updates.reverse()
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=intro),
        dict(role="assistant", content="What should I update?"),
    ]
    if rng.choice([True, False]):
        messages.extend(
            [
                dict(role="user", content=updates.pop(0) + " Wait for one more note."),
                dict(role="assistant", content="I'll wait."),
            ]
        )
    messages.append(dict(role="user", content=" ".join([*updates, followup])))
    messages.append(
        dict(
            role="assistant",
            content=output,
            reasoning_content=f"Final venue: {target}. Date: {day}. Capacity: "
            f"{stations} * {per_station} = {stations*per_station}.",
        )
    )
    return messages


def examples(seed: int, pairs: int, arm: Arm) -> list[list[Message]]:
    """Use identical shuffled target order across both arms."""
    rows = [conversation(seed, i, accepted, arm) for i in range(pairs) for accepted in (False, True)]
    random.Random(seed).shuffle(rows)
    return rows
