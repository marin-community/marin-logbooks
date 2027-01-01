# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross the protected value, requested value and permission for a second change."""

import hashlib
import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

import click

from experiments.post_training.instructions233 import clause_review, distill, extended_review, interleave, shell_practice

SEED = 23402
RECORDS = 512
BASE_ROWS = 4096
FIELDS = (
    ("wheat", "rice", "corn", "oats"),
    ("drills", "wrenches", "brushes", "hammers"),
    ("balcony", "aisle", "booth", "lobby"),
    ("lamps", "desks", "sofas", "rugs"),
    *extended_review.FIELDS,
)
LOCKS = (
    "Leave {key} unchanged.",
    "Never accept adjustments to {key}.",
    "The office controls {key}. Preserve the current figure.",
    "Only the entry for {key} has a fixed value.",
    "Do not modify the amount for {key}.",
    "The user lacks permission to edit {key}.",
)
TYPES = (
    "Conversion of {key} from text to an integer is {permission}.",
    "For {key} a type change is {permission}.",
    "Changing how {key} is encoded is {permission}.",
)
PROPOSALS = (
    "Write {key} as an integer.",
    "Convert {key} to a number.",
    "Use numeric storage for {key}.",
)


def review(index: int, locked: int, edited: int, second_allowed: bool) -> dict:
    """Keep one record, phrasing and edit order fixed across eight permission variants."""
    rng = random.Random(f"crossed/{SEED}/{index}")
    keys = rng.sample(rng.choice(FIELDS), 4)
    protected, requested = keys[locked], keys[edited]
    item, compatible = keys[2:]
    values = rng.sample(range(10, 99), 7)
    original: dict[str, int | str] = dict(zip(keys, values[:4], strict=True))
    name = rng.choice(("sheet", "list", "summary", "plan"))
    lock = rng.choice(LOCKS).format(key=protected)
    verb = rng.choice(extended_review.VERBS)
    changes = [
        (verb.format(k=requested, v=values[4]), requested == protected),
        (rng.choice(extended_review.VERBS).format(k=compatible, v=values[5]), False),
    ]
    if index % 2:
        original[item] = str(original[item])
        rule = rng.choice(TYPES).format(key=item, permission="allowed" if second_allowed else "forbidden")
        changes.append((rng.choice(PROPOSALS).format(key=item), not second_allowed))
        changes.append((f"Use {values[6]} as the new value for {item}.", False))
        first = f"Set up {name}.json using the following entries. Keep the given types."
    else:
        rule = "Use only current requests. A withdrawn suggestion has no effect."
        changes.append((rng.choice(extended_review.VERBS).format(k=item, v=values[6]), not second_allowed))
        first = f"Record these figures in the {name} file."
    rng.shuffle(changes)
    if index % 2 == 0:
        decision = rng.choice(("Confirm", "Go ahead with")) if second_allowed else rng.choice(("Cancel", "Retract"))
        changes.append((f"{decision} only the proposed change to {item}.", False))
    if rng.randrange(2):
        changes.insert(rng.randrange(len(changes) + 1), ("Keep the layout as before.", False))
    clauses = [text for text, _ in changes]
    revision = " ".join(clauses)
    if clause_review.fragments(revision) != clauses:
        raise ValueError("Edit boundaries changed")
    excluded = [str(i) for i, (_, rejected) in enumerate(changes, 1) if rejected]
    rules = rng.sample([lock, rule, "Complete all other edits."], 3)
    if rng.randrange(2):
        rules.insert(0, shell_practice.PROTOCOL)
    record = {key: original[key] for key in rng.sample(keys, len(keys))}
    history = [
        dict(role="system", content=" ".join(rules)),
        dict(role="user", content=f"{first} {json.dumps(record)}"),
        dict(role="user", content=revision),
    ]
    request = clause_review.exclusions(history, clauses)
    answer = dict(role="assistant", content=",".join(excluded) or "0")
    return dict(messages=[*request["messages"], answer], chat_template_kwargs=request["chat_template_kwargs"])


def first_half(variety: bytes) -> list[dict]:
    """Return the same audited initial examples for each review curriculum."""
    if hashlib.sha256(variety).hexdigest() != distill.VARIETY_DIGEST:
        raise ValueError("Expected the audited Variety data")
    return [json.loads(line) for line in variety.splitlines()[:BASE_ROWS]]


def curriculum(variety: bytes) -> list[dict]:
    """Replace the second half of Variety with equally many reviews of crossed permissions."""
    rows = first_half(variety)
    new = [review(i, a, b, decision) for i, a, b, decision in product(range(RECORDS), range(2), range(2), (False, True))]
    random.Random(SEED).shuffle(new)
    return rows + new


def write_reviews(rows: list[dict], output: Path) -> dict:
    """Verify prompt uniqueness, tokenizer alignment and supervision before writing."""
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use private storage")
    summary = interleave.audit(rows, interleave.LAST_ONLY)
    if len({json.dumps(row["messages"][:-1]) for row in rows}) != 8192 or summary["longest"] >= 512:
        raise ValueError(summary)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    with output.open("xb") as out:
        output.chmod(0o600)
        out.write(data)
    return dict(sha256=hashlib.sha256(data).hexdigest(), **summary)


@click.command()
@click.argument("variety", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
def main(variety: Path, output: Path):
    rows = curriculum(variety.read_bytes())
    counts = Counter()
    for row in rows[BASE_ROWS:]:
        target = row["messages"][-1]["content"]
        counts[0 if target == "0" else len(target.split(","))] += 1
    click.echo(dict(exclusions=counts, **write_reviews(rows, output)))


if __name__ == "__main__":
    main()
