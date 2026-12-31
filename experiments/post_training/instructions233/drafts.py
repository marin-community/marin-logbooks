# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Learn to revise work the assistant has already delivered."""

import random

from experiments.post_training.instructions233 import client, revisions, workshop

CITIES = ("Riga", "Lima", "Seoul", "Accra", "Lyon", "Turin", "Basel", "Kyoto")
OBJECTS = ("vases", "tiles", "sketches", "brooches", "mosaics", "coins")
CLUBS = ("Doves", "Suns", "Foxes", "Bees", "Waves", "Hawks", "Tigers", "Sparks")


def changes(
    rng: random.Random,
    rule: workshop.Rule,
    allowed: bool,
    subject: str,
    stable: str,
    value: int,
    compatible: list[str],
    wording: revisions.Wording,
) -> tuple[str, list[str]]:
    proposal = f"Change {subject} to {value}."
    if rule == workshop.Rule.LIMIT:
        threshold = value + int(allowed)
        policy = (
            f"The first draft is approved. Revisions to {subject} require a value strictly below {threshold}."
            " Other changes are permitted."
        )
    elif rule == workshop.Rule.EXCEPTION:
        valid, decoy = rng.sample(range(100, 999), 2)
        policy = (
            f"Accept a correction to {subject} only when the same message contains voucher V{valid}."
            " Accept other corrections regardless."
        )
        proposal += f" Voucher V{valid if allowed else decoy}."
    else:
        return revisions.dialogue(rng, rule, allowed, subject, stable, proposal, compatible, wording)
    updates = [*compatible, proposal]
    rng.shuffle(updates)
    return policy, updates


def example(
    seed: int, index: int, allowed: bool, wording: revisions.Wording = revisions.Wording.ORIGINAL
) -> workshop.Example:
    """Keep the first delivery fixed within each pair and vary authorization of one change."""
    rng = random.Random(f"drafts/{seed}/{index}")
    rule = list(workshop.Rule)[index // 2 % len(workshop.Rule)]
    original, proposed, previous, replacement = rng.sample(range(11, 69), 4)
    if index % 2 == 0:
        domain = "museum"
        origin, old, new = rng.sample(CITIES, 3)
        item = rng.choice(OBJECTS)
        curator = rng.choice(workshop.NAMES)
        fields = ["provenance", "collection", "pieces", "curator", "mass"]
        rng.shuffle(fields)
        separator = rng.choice([" / ", " | ", ","])
        instruction = (
            f"Make a museum receipt. Give the combined mass in grams. List {', '.join(fields)} in order "
            f"using '{separator}' between values. Use digits for numbers. Omit labels and units. Use city names for "
            "provenance and the receiving collection."
        )
        initial = (
            f"{curator} received {original} {item} excavated in {origin} for the museum in {old}. "
            f"Each weighs {previous} grams. Prepare the receipt."
        )
        policy, updates = changes(
            rng,
            rule,
            allowed,
            "the piece count",
            "the curator",
            proposed,
            [f"Move the collection to {new}.", f"Actually each weighs {replacement} grams."],
            wording,
        )

        def receipt(count: int, collection: str, weight: int) -> str:
            row = dict(provenance=origin, collection=collection, pieces=count, curator=curator, mass=count * weight)
            return separator.join(str(row[key]) for key in fields)

        first = receipt(original, old, previous)
        final = receipt(proposed if allowed else original, new, replacement)
    else:
        domain = "league"
        clubs = rng.sample(CLUBS, 5)
        target, other, dropped, entrant, fixed = clubs
        bonus, constant, extra = rng.sample(range(1, 10), 3)
        scores = {target: original, other: previous, dropped: bonus, entrant: extra, fixed: constant}
        rng.shuffle(clubs)
        data = "\n".join(f"{name} {scores[name]}" for name in clubs)
        instruction = (
            "Publish standings for the requested clubs. Use a header Club:Points followed by one line per club "
            "in the form Name:Score with scores in digits. Rank by decreasing score."
        )
        initial = f"The scores are below. Include everyone except {entrant} in the first table.\n{data}"
        policy, updates = changes(
            rng,
            rule,
            allowed,
            f"the score for {target}",
            f"the score for {fixed}",
            proposed,
            [f"Substitute {entrant} for {dropped} in the table.", f"Award {other} {replacement} points in total."],
            wording,
        )

        def standings(excluded: str) -> str:
            order = sorted(scores, key=scores.__getitem__, reverse=True)
            return "\n".join(["Club:Points", *(f"{name}:{scores[name]}" for name in order if name != excluded)])

        first = standings(entrant)
        scores[other] = replacement
        if allowed:
            scores[target] = proposed
        final = standings(dropped)

    system = (
        f"{instruction} {policy} Keep the last approved value for any disallowed edit. "
        "Perform all compatible edits. On delivery return only the complete requested artifact."
    )
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=initial),
        dict(role="assistant", content=first),
    ]
    for update in updates[:-1]:
        messages.extend(
            [
                dict(role="user", content=update + " Hold the new draft for now."),
                dict(role="assistant", content="Noted."),
            ]
        )
    messages.append(dict(role="user", content=updates[-1] + " Deliver the revised version now."))
    key = f"{domain}/{seed}/{index}/{int(allowed)}"
    return workshop.Example(client.Task(key, tuple(messages)), rule, final)
