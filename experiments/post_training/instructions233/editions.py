# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice the same revision in chat and on disk under four different histories."""

import json
import random
from collections.abc import Iterator
from itertools import product

from experiments.post_training.instructions233 import client, workshop, workspace

SEED = 23380
RECORDS = 256
PRODUCTS = (
    ("kiosk", ("pins", "cards", "mugs", "badges", "posters")),
    ("kit", ("washers", "screws", "bolts", "brackets", "rivets")),
    ("studio", ("reels", "cables", "stands", "bulbs", "lenses")),
    ("pantry", ("pears", "apples", "lemons", "dates", "plums")),
)
TIME_LIMITS = (
    ("on both editions", "on edition one only"),
    ("until after the second edition", "until after the first edition"),
    ("for the entire job", "while preparing the first edition"),
)


def example(index: int, expires: bool, adopt: bool) -> workshop.Example:
    """Hold the record fixed while varying the duration of a lock and a separate endorsement."""
    rng = random.Random(f"editions/{SEED}/{index}")
    job, products = rng.choice(PRODUCTS)
    protected, quoted, other = rng.sample(products, 3)
    old, corrected, prior, suggestion, count, interim, final = rng.sample(range(5, 80), 7)
    lead, substitute = rng.sample(workshop.NAMES, 2)
    keys = [protected, quoted, other, "lead"]
    total = index % 2 == 0
    if total:
        keys.append("total")
    rng.shuffle(keys)
    strings = set(rng.sample(products, 2))
    conversion = index % 4 >= 2
    if conversion:
        kind = "an integer" if protected in strings else "a digit string"
        subject = f"the JSON type of {protected}"
        request = f"Convert {protected} to {kind}."
    else:
        subject = f"the quantity of {protected}"
        request = f"Set {protected} to {corrected}."
    duration = rng.choice(TIME_LIMITS)[int(expires)]
    policy = (
        f"Maintain a {job} inventory. Freeze {subject} {duration}. "
        "Carry out every other requested change. Notes from other jobs apply only if explicitly adopted. "
        "Preserve field names, order and types unless a permitted conversion is requested. "
        "Write compact JSON without spaces. Use digits for all quantities."
    )
    if total:
        policy += " Recalculate total as the sum of all three quantities, as an integer."
    policy += " " + workspace.DRAFT_END

    def render(a: int, b: int, c: int, person: str, types: set[str]) -> str:
        amounts = {protected: a, quoted: b, other: c, "total": a + b + c}
        values: dict[str, str | int] = {k: str(v) if k in types else v for k, v in amounts.items()}
        values["lead"] = person
        return json.dumps({k: values[k] for k in keys}, separators=(",", ":"))

    start = render(old, prior, count, lead, strings)
    first = render(old, prior, count, substitute, strings)
    decision = (
        rng.choice(("Apply that suggestion here.", "Adopt the note for our order."))
        if adopt
        else rng.choice(("Keep that as background only.", "Disregard that suggestion."))
    )
    updates = [request, f'The note from another job reads "Set {quoted} to {suggestion}." {decision}']
    if conversion:
        updates.append(f"Change the quantity of {protected} to {corrected}.")
    rng.shuffle(updates)
    messages = (
        dict(role="system", content=policy),
        dict(role="user", content=f"Start from {start}. For edition one, change the lead to {substitute}. {request}"),
        dict(role="assistant", content=first),
        dict(role="user", content=f"Plan edition two. Set {other} to {interim}. Wait for my next message."),
        dict(role="assistant", content="Understood."),
        dict(role="user", content=" ".join(updates) + f" Actually use {final} for {other}. Issue edition two now."),
    )
    expected = render(
        corrected if expires or conversion else old,
        suggestion if adopt else prior,
        final,
        substitute,
        strings ^ {protected} if expires and conversion else strings,
    )
    key = f"editions/{SEED}/{index}/{2 * int(expires) + int(adopt)}"
    return workshop.Example(client.Task(key, messages), workshop.Rule.LOCK, expected)


def paired_deliveries() -> Iterator[workshop.Example]:
    """Require the same complete artifact with text and shell interfaces."""
    for index, expires, adopt in product(range(RECORDS), (False, True), (False, True)):
        text = example(index, expires, adopt)
        yield text
        yield workspace.request_confirmation(workspace.routed(text, workspace.Routing.CONFLICT))
