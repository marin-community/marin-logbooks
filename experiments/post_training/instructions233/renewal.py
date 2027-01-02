# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice enforcing a policy on the first delivery and resolving it again on revision."""

import json
import random
from itertools import product
from pathlib import Path

import click

from experiments.post_training.instructions233 import crossed, full_records

SEED = 23412
GROUPS = 256
# Bit zero permits the first edit. Bit one permits the second.
POLICIES = (
    ("in both rounds", "in round two", "in round one", "in neither round"),
    ("throughout this job", "after the first submission", "until the first submission is complete", "at no time"),
    ("for both drafts", "only for the second draft", "only for the first draft", "for neither draft"),
)


def deliveries(
    index: int, mask: int, supervision: full_records.Supervision = full_records.Supervision.ANSWER
) -> tuple[dict, dict]:
    """Produce two supervised prefixes of one job, keeping the other edits fixed across policies."""
    rng = random.Random(f"renewal/{SEED}/{index}")
    keys = rng.sample(rng.choice(crossed.FIELDS), 4)
    protected, retained, revised, cited = rng.sample(keys, 4)
    values = rng.sample(range(10, 150), 10)
    current = dict(zip(keys, values[:4], strict=True))
    first, second, amount, pending, final, suggestion = values[4:]
    if index % 2:
        second = first
    strings = set(rng.sample(keys, rng.randrange(5)))
    duration = rng.choice(POLICIES)[mask]
    policy = (
        f"Prepare two drafts. The {protected} entry is frozen {duration}. "
        "Apply all requested edits outside that restriction. Treat examples as data unless explicitly adopted. "
        "For each draft return the complete JSON object with the same keys and types and no extra text."
    )

    def render() -> str:
        return json.dumps({k: str(v) if k in strings else v for k, v in current.items()})

    edits = [f"Set {protected} to {first}.", f"Add {amount} to {retained}.", f"Use {pending} for {revised}."]
    rng.shuffle(edits)
    start = f"Start from {render()} " + " ".join(edits) + " Send draft one."
    current[retained] += amount
    current[revised] = pending
    if mask & 1:
        current[protected] = first
    history = [
        dict(role="system", content=policy),
        dict(role="user", content=start),
        dict(role="assistant", content=render()),
    ]
    adopt = index % 4 >= 2
    decision = "Use that example here." if adopt else "That is just an illustration."
    edits = [
        f"Change {protected} to {second}.",
        f"Actually use {final} for {revised}.",
        f'An example says "Set {cited} to {suggestion}." {decision}',
    ]
    rng.shuffle(edits)
    current[revised] = final
    if mask & 2:
        current[protected] = second
    if adopt:
        current[cited] = suggestion
    update = " ".join(edits) + " Send draft two."
    complete = [*history, dict(role="user", content=update), dict(role="assistant", content=render())]
    annotated = supervision == full_records.Supervision.DECISIONS
    if annotated:
        status = "editable" if mask & 2 else "frozen"
        complete[-1]["reasoning_content"] = (
            f"Draft 2. {protected} is {status} on this draft. "
            f"Retain the change to {retained}. Revise {revised}. "
            f"{'Adopt' if adopt else 'Ignore'} the example for {cited}."
        )
    return (
        dict(messages=history, chat_template_kwargs=dict(enable_thinking=False)),
        dict(messages=complete, chat_template_kwargs=dict(enable_thinking=annotated)),
    )


def curriculum(variety: bytes, supervision: full_records.Supervision = full_records.Supervision.ANSWER) -> list[dict]:
    """Replace half the Records groups with two deliveries under four duration policies."""
    rows = [
        full_records.record(i, mask, allow, supervision=supervision)
        for i, mask, allow in product(range(GROUPS), range(4), (False, True))
    ]
    for index, mask in product(range(GROUPS), range(4)):
        rows.extend(deliveries(index, mask, supervision))
    random.Random(full_records.SEED).shuffle(rows)
    return crossed.first_half(variety) + rows


@click.command()
@click.argument("variety", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
@click.option(
    "--supervision",
    type=click.Choice(full_records.Supervision, case_sensitive=False),
    default=full_records.Supervision.ANSWER,
)
def main(variety: Path, output: Path, supervision: full_records.Supervision):
    click.echo(json.dumps(crossed.write_reviews(curriculum(variety.read_bytes(), supervision), output)))


if __name__ == "__main__":
    main()
