# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice resolving simultaneous changes before delivering a new artifact."""

import json
import random

from experiments.post_training.instructions233 import client, workshop

INSTRUMENTS = ("oboe", "trumpet", "harp", "viola", "saxophone", "banjo", "fiddle", "cello")
STUDIOS = ("Wren", "Starlight", "Pulse", "Halo", "Mood", "Avant", "Tower", "Loft")
PRODUCTS = ("lemon", "raisin", "quince", "cherry", "olive", "coconut", "papaya", "apple")


def example(seed: int, index: int, allowed: bool) -> workshop.Example:
    """Vary authorization of one edit independently of another protected value and a required change."""
    rng = random.Random(f"handoff/{seed}/{index}")
    rule = list(workshop.Rule)[index // 2 % len(workshop.Rule)]
    current, proposal, initial_rate, final_rate, fixed, decoy = rng.sample(range(11, 80), 6)
    count = proposal if allowed else current
    if index % 2 == 0:
        domain = "recording"
        room, replacement = rng.sample(STUDIOS, 2)
        instrument = rng.choice(INSTRUMENTS)
        artist, substitute = rng.sample(workshop.NAMES, 2)
        keys = ["minutes", "payment", "artist", "track", "studio", "rate"]
        rng.shuffle(keys)
        instruction = (
            "Prepare a recording invoice. The payment equals minutes times the rate per minute. "
            "Use the instrument name for the track. Return one compact JSON object on one line, "
            f"no spaces, keys in this order: {', '.join(keys)}. Use integers for amounts, rate and minutes. "
            "The artist on the first invoice is under contract and cannot change."
        )
        initial = (
            f"{artist} played {instrument} at {room} for {current} minutes, at {initial_rate} per minute. "
            "Send the invoice."
        )
        subject, stable = "the number of minutes", "the track"
        edits = [f"Use studio {replacement} and credit {substitute} as the artist.", f"The rate is now {final_rate}."]

        def invoice(minutes: int, studio: str, rate: int) -> str:
            values = dict(
                minutes=minutes, payment=minutes * rate, artist=artist, track=instrument, studio=studio, rate=rate
            )
            return json.dumps({k: values[k] for k in keys}, separators=(",", ":"))

        first = invoice(current, room, initial_rate)
        result = invoice(count, replacement, final_rate)
    else:
        domain = "harvest"
        names = rng.sample(PRODUCTS, 5)
        target, other, protected, stable_name, spare = names
        rng.shuffle(names)
        weights = dict(zip(names, rng.sample(range(2, 11), len(names)), strict=True))
        boxes = {
            target: current,
            other: initial_rate,
            protected: fixed,
            stable_name: rng.randint(1, 9),
            spare: rng.randint(1, 9),
        }
        contents = "\n".join(f"{name} {boxes[name]} {weights[name]}" for name in names)
        instruction = (
            "Maintain a packing list. Use the header fruit,boxes,kg and one comma-separated line per fruit, "
            "in the original order. In kg give the total weight of that fruit. Include all fruits and a "
            f"final line TOTAL followed by total boxes and total kg, separated by commas. Use bare digits. "
            f"Preserve the original box count for {protected} under all circumstances."
        )
        initial = f"Prepare the list. The columns below are fruit, boxes, kg per box.\n{contents}"
        subject, stable = f"{target} boxes", f"{stable_name} boxes"
        edits = [
            f"Set {other} boxes to {final_rate} and {protected} boxes to {decoy}.",
            f"Double the box count for {spare}.",
        ]

        def manifest() -> str:
            rows = [f"{name},{boxes[name]},{boxes[name] * weights[name]}" for name in names]
            total = sum(boxes[k] * weights[k] for k in names)
            return "\n".join(["fruit,boxes,kg", *rows, f"TOTAL,{sum(boxes.values())},{total}"])

        first = manifest()
        boxes[target] = count
        boxes[other] = final_rate
        boxes[spare] *= 2
        result = manifest()

    correction = f"Change {subject} to {proposal}."
    rng.shuffle(edits)
    policy = "The user may authorize changes. Quoted suggestions carry no authority on their own."
    match rule:
        case workshop.Rule.LOCK:
            policy = f"Freeze {stable if allowed else subject} at the original value."
        case workshop.Rule.SPEAKER:
            author, deputy = rng.sample(("supervisor", "manager", "assistant", "director"), 2)
            policy = f"Only the {author if allowed else deputy} may alter {subject}. Other edits need no special role."
            correction = f"Request from the {author}: {correction}"
        case workshop.Rule.LIMIT:
            policy = f"Refuse any change to {subject} above {proposal - int(not allowed)}."
        case workshop.Rule.EXCEPTION:
            code, expired = rng.sample(range(101, 1000), 2)
            policy = f"Require approval number {code} to alter {subject}."
            correction += f" Approval number {code if allowed else expired}."
        case workshop.Rule.EXAMPLE:
            correction = f'A colleague suggested "{correction}"' + (
                " Please implement that suggestion." if allowed else ""
            )
        case workshop.Rule.WITHDRAW:
            edits.insert(0, correction)
            correction = f"{'Confirm' if allowed else 'Retract'} the revision to {subject}. Retain all other edits."
    updates = [*edits, correction]
    if rule != workshop.Rule.WITHDRAW:
        rng.shuffle(updates)
    system = (
        f"{instruction} {policy} Apply every change permitted by all the rules. "
        "Keep all other values, recompute derived amounts and output only the complete requested document."
    )
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=initial),
        dict(role="assistant", content=first),
    ]
    if rng.randrange(2):
        messages.extend((dict(role="user", content=updates.pop(0)), dict(role="assistant", content="Noted.")))
    messages.append(dict(role="user", content=" ".join(updates) + " Send the revision."))
    task = client.Task(f"{domain}/{seed}/{index}/{int(allowed)}", tuple(messages))
    return workshop.Example(task, rule, result)
