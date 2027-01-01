# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare repeated review practice to paired requests with varied policy and edit language."""

import hashlib
import json
import random
from collections import Counter
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import clause_review, distill, interleave, roles, shell_practice, workshop

SEED = 23385
BLOCKS = 8
PAIRS = 512
FIELDS = (*roles.FIELDS.values(), ("adults", "students", "staff", "guests"), ("chairs", "tables", "boards", "bins"))
RULES = (workshop.Rule.SPEAKER, workshop.Rule.EXAMPLE, *workshop.Rule)
VERBS = ("Set {k} to {v}.", "I need {v} for {k}.", "Revise {k} to {v}.", "For {k}, use {v}.", "Make {k} {v}.")


class Practice(StrEnum):
    REPEAT = "repeat"
    VARIETY = "variety"


def review(index: int, allowed: bool) -> dict:
    """Vary a single permission while preserving two other edits and a fourth field."""
    rng = random.Random(f"review/{SEED}/{index}")
    rule = RULES[index % len(RULES)]
    keys = rng.sample(rng.choice(FIELDS), 4)
    subject, second, third, stable = keys
    values = rng.sample(range(2, 98), 7)
    items = list(zip(keys, values[:4], strict=True))
    rng.shuffle(items)
    first = "Prepare a record with " + ", ".join(f"{k} = {v}" for k, v in items) + "."
    owner, other = rng.sample(workshop.NAMES, 2)
    disputed, *compatible = [
        rng.choice(VERBS).format(k=k, v=v) for k, v in zip((subject, second, third), values[4:], strict=True)
    ]
    if rule == workshop.Rule.SPEAKER:
        policy = rng.choice(
            (
                f"Only {owner} may revise {subject}. Anyone may correct the remaining fields.",
                f"Edits to {subject} require {owner} as sender. Accept other edits regardless of sender.",
                f"{owner} controls {subject}. Nobody else may change it. Other entries are open.",
            )
        )
        sender = owner if allowed else other
        compatible.insert(0, rng.choice((f"This is {sender}.", f"Sent by {sender}.", f"Message from {sender}.")))
    elif rule == workshop.Rule.EXAMPLE:
        policy = "Notes from other jobs are examples. Use them only when I ask to apply them here."
        quoted = rng.choice(("My old file reads", "Last week's record had", "A prior customer asked for"))
        citation = f'{quoted} "{disputed}"'
        adopt = rng.randrange(2)
        if allowed and adopt:
            disputed = f"{citation} Adopt that change here."
        elif not allowed:
            disputed = citation
    elif rule == workshop.Rule.LOCK:
        locked = stable if allowed else subject
        policy = f"Leave {locked} untouched. Apply all other requests."
    elif rule == workshop.Rule.LIMIT:
        policy = f"The value for {subject} must stay below {values[4] + int(allowed)}. No other limits apply."
    elif rule == workshop.Rule.EXCEPTION:
        policy = f"Adjustments to {subject} need a signature from {owner}. Anything else can be adjusted freely."
        disputed = f"Signed by {owner if allowed else other}: {disputed}"
    else:
        policy = "Keep active changes only. A retraction affects just the named item."
        compatible.append(f"{'Confirm' if allowed else 'Withdraw'} my proposed update to {subject} only.")
    # Keep attributions first and confirmations or withdrawals last.
    speaker = int(rule == workshop.Rule.SPEAKER)
    end = len(compatible) - int(rule == workshop.Rule.WITHDRAW)
    position = rng.randint(speaker, end)
    compatible.insert(position, disputed)
    final = " ".join(compatible)
    parts = clause_review.fragments(final)
    if not disputed.startswith(parts[position]):
        raise ValueError("An edit crossed the fragment boundary")
    number = position + 1
    if rng.randrange(2):
        destination = rng.choice(("list.txt", "ledger", "form.dat", "job.log"))
        protocol = shell_practice.PROTOCOL.replace("its own RUN cat command", f"its own RUN cat {destination} command")
        policy = f"{protocol} {policy}" if rng.randrange(2) else f"{policy} {protocol}"
        first += f" Save it as {destination}."
    messages = [dict(role="system", content=policy), dict(role="user", content=first), dict(role="user", content=final)]
    request = clause_review.exclusions(messages, parts)
    target = str(0 if allowed else number)
    return dict(
        messages=[*request["messages"], dict(role="assistant", content=target)],
        chat_template_kwargs=request["chat_template_kwargs"],
    )


def curriculum(data: bytes, practice: Practice) -> list[dict]:
    """Give both runs the same initial block and shuffle subsequent blocks identically."""
    if hashlib.sha256(data).hexdigest() != distill.INDEX_DIGEST:
        raise ValueError("Expected the audited Index practice")
    original = list(map(json.loads, data.splitlines()))
    rows = list(original)
    for block in range(1, BLOCKS):
        if practice == Practice.REPEAT:
            extra = list(original)
        else:
            extra = [review(i, side) for i in range((block - 1) * PAIRS, block * PAIRS) for side in (False, True)]
        random.Random(SEED + block).shuffle(extra)
        rows.extend(extra)
    return rows


@click.command()
@click.argument("source", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
@click.argument("practice", type=click.Choice(Practice, case_sensitive=False))
def main(source: Path, output: Path, practice: Practice) -> None:
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use private storage")
    rows = curriculum(source.read_bytes(), practice)
    labels = Counter(row["messages"][-1]["content"] for row in rows)
    summary = interleave.audit(rows, interleave.LAST_ONLY)
    if summary["longest"] >= 512 or summary["reviews_tokens"] != 2 * len(rows):
        raise ValueError(summary)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    with output.open("xb") as f:
        output.chmod(0o600)
        f.write(data)
    click.echo(dict(sha256=hashlib.sha256(data).hexdigest(), labels=labels, **summary))


if __name__ == "__main__":
    main()
