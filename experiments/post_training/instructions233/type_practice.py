# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teach a separate decision about fixed and editable JSON types."""

import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, crossed, representation

SEED = 23408
RECORDS = 512


def permission(keys: list[str], editable: set[str], variant: int) -> str:
    if not editable:
        return ("The original types are permanent.", "No user has permission to change field types.")[variant]
    if len(editable) == len(keys):
        return ("The user may convert any field.", "Accept any edits to the data types.")[variant]
    names = ", ".join(key for key in keys if key in editable)
    return (
        f"Allow type changes only to these entries: {names}.",
        f"Only the following fields have editable types: {names}.",
    )[variant]


def example(index: int, mask: int, view: representation.View) -> dict:
    """Vary the two proposed edits' authority while keeping each input history fixed."""
    rng = random.Random(f"field-review/{SEED}/{index}")
    keys = rng.sample(rng.choice(crossed.FIELDS), rng.choice([2, 2, 3, 4]))
    first, second = rng.sample(keys, 2)
    editable = {key for bit, key in enumerate([first, second]) if mask & (1 << bit)}
    integers = {key for key in keys if rng.randrange(2)}
    order = rng.sample(keys, len(keys))
    mapping = ", ".join(f"{key} ({'integer' if key in integers else 'string'})" for key in order)
    rule = f"Starting field types: {mapping}."
    if len(integers) == 1 and index % 2:
        (key,) = integers
        rule = f"Begin with an integer for {key}. Use strings for the rest."
    elif not integers and index % 2:
        rule = "All entries start as text."
    policies = [rule, permission(keys, editable, rng.randrange(2)), "Correcting a value is always allowed."]
    rng.shuffle(policies)
    policy = f"Write a JSON record with keys {', '.join(keys)}. " + " ".join(policies)
    values = dict(zip(keys, rng.sample(range(10, 90), len(keys)), strict=True))
    intro = "Set up this record. " + ", ".join(f"{k} = {v}" for k, v in values.items())
    updates = [f"Change the value of {rng.choice(keys)} to {rng.randrange(100, 200)}."]
    active = set()
    for name in (first, second):
        kind = "a string" if name in integers else "an integer"
        proposal = rng.choice([f"Store {name} as {kind}.", f"Convert {name} to {kind}."])
        if rng.randrange(5):
            updates.append(proposal)
            active.add(name)
        else:
            updates.append(f'An example from a different job says "{proposal}" Ignore that example.')
    rng.shuffle(updates)
    if active and rng.randrange(4) == 0:
        key = rng.choice(sorted(active))
        updates.append(f"Cancel only my conversion of {key}. Keep the other requests.")
        active.remove(key)
    if index % 2:
        updates = [" ".join(updates[:2]), *updates[2:]]
    messages = [dict(role="system", content=policy)]
    for text in [intro, *updates]:
        messages.extend([dict(role="user", content=text), dict(role="assistant", content="Recorded.")])
    messages.append(dict(role="user", content="Send the record."))
    task = client.Task(f"practice/{index}/{mask}", tuple(messages))
    fields = rng.sample(keys, len(keys))
    query = representation.review(task, fields, view)
    final = integers ^ (editable & active)
    answer = "".join(
        "K" if view == representation.View.POLICY and k in editable else "I" if k in final else "S" for k in fields
    )
    return dict(
        messages=[*query.messages, dict(role="assistant", content=answer)],
        chat_template_kwargs=dict(enable_thinking=False),
    )


def curriculum(variety: bytes) -> list[dict]:
    # Distinct histories can share a policy. Keep the full group or skip it as a unit.
    rows = []
    seen = set()
    for index in range(RECORDS * 2):
        group = [example(index, mask, view) for mask, view in product(range(4), representation.View)]
        prompts = {json.dumps(row["messages"][:-1]) for row in group}
        if len(prompts) == len(group) and seen.isdisjoint(prompts):
            rows.extend(group)
            seen.update(prompts)
        if len(rows) == RECORDS * 8:
            break
    else:
        raise ValueError("Insufficient distinct permissions")
    random.Random(SEED).shuffle(rows)
    return crossed.first_half(variety) + rows


@click.command()
@click.argument("variety", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
def main(variety: Path, output: Path):
    rows = curriculum(variety.read_bytes())
    counts = Counter(c for r in rows[crossed.BASE_ROWS :] for c in r["messages"][-1]["content"])
    click.echo(json.dumps(dict(labels=counts, **crossed.write_reviews(rows, output))))


if __name__ == "__main__":
    main()
