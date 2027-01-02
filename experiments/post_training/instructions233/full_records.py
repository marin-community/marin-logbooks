# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice issuing complete corrected records under independent type and value rules."""

import json
import random
from collections import Counter
from enum import StrEnum
from itertools import product
from pathlib import Path

import click

from experiments.post_training.instructions233 import crossed, extended_review, type_practice, workshop

SEED = 23409
RULES = (workshop.Rule.LOCK, workshop.Rule.EXAMPLE, workshop.Rule.WITHDRAW, workshop.Rule.LIMIT)


def correction(rule: workshop.Rule, key: str, old: int, new: int, allowed: bool) -> tuple[str, str, str]:
    """Return a value rule, proposal and subsequent decision independently of type permissions."""
    change = f"Set {key} to {new}."
    if rule == workshop.Rule.LOCK:
        policy = (
            "Every value can change." if allowed else f"The original value of {key} is fixed. Other values are open."
        )
        return policy, change, ""
    if rule == workshop.Rule.EXAMPLE:
        policy = "Apply quoted recommendations only when explicitly adopted."
        decision = "Use that recommendation here." if allowed else "That recommendation is for reference only."
        return policy, f'An older plan recommends "{change}"', decision
    if rule == workshop.Rule.WITHDRAW:
        decision = "Confirm" if allowed else "Cancel"
        return "Respect withdrawals.", change, f"{decision} just my change to the value of {key}."
    if rule == workshop.Rule.LIMIT:
        if new <= old:
            raise ValueError("The original value must be valid under both limits")
        maximum = new if allowed else new - 1
        return f"Reject values above {maximum} for {key}. Other values are open.", change, ""
    raise ValueError(rule)


class Supervision(StrEnum):
    ANSWER = "answer"
    DECISIONS = "decisions"


class Language(StrEnum):
    ORIGINAL = "original"
    VARIED = "varied"


# The record task always has two or more protected fields. Each sentence
# either lists every exception to a lock or every exception to an open policy.
POLICIES = (
    "The operator has permission to convert the types of these fields and no others: {open}.",
    "Apply the requested conversions for {open}. Leave the remaining field types intact.",
    "Editable data types belong exclusively to {open}.",
    "For type conversions the access list is {open}. Reject conversions outside that list.",
    "Type edits are permitted for {open} and forbidden for {fixed}.",
    "A conversion can be approved only for {open}. Approve all such requests.",
    "Honor a change of representation on {open} only.",
    "The sole exceptions to the ban on changing types are {open}. Accept conversions there.",
)
LOCKS = (
    "Keep every field in its starting type.",
    "Conversions between numbers and text are disabled.",
    "The operator has no authority to change data types.",
    "Decline all proposed type edits.",
)
EXCEPTIONS = (
    "Keep the types of {fixed} fixed. Accept conversions on any other field.",
    "Accept type edits except on these protected entries: {fixed}.",
    "The types of {fixed} must remain unchanged. All other types can be updated.",
    "Reject conversions affecting {fixed}. Accept the rest.",
)


def varied_policy(index: int, keys: list[str], editable: set[str], variant: int) -> str:
    """Use one template family per group while varying its permission list."""
    if not editable < set(keys):
        raise ValueError("Expected at least one fixed field")
    rng = random.Random(f"clauses/{index}")
    order = rng.sample(keys, len(keys))
    template = rng.choice((*POLICIES, *EXCEPTIONS, "original"))
    if template == "original":
        return type_practice.permission(keys, editable, variant)
    if not editable and template in POLICIES:
        return rng.choice(LOCKS)
    return template.format(
        open=", ".join(k for k in order if k in editable),
        fixed=", ".join(k for k in order if k not in editable),
    )


def record(
    index: int,
    mask: int,
    allowed: bool,
    language: Language = Language.ORIGINAL,
    supervision: Supervision = Supervision.ANSWER,
) -> dict:
    """Cross two independent conversions with a value decision on the same request."""
    rng = random.Random(f"records/{SEED}/{index}")
    keys = rng.sample(rng.choice(crossed.FIELDS), 4)
    first, second, other, _ = keys
    disputed, compatible = rng.sample([first, other], 2)
    integers = {k for k in keys if rng.randrange(2)}
    editable = {k for i, k in enumerate([first, second]) if mask & (1 << i)}
    numbers = rng.sample(range(5, 150), 7)
    values = dict(zip(keys, numbers[:4], strict=True))
    revision, prior, final = numbers[4:]
    early = rng.choice((second, compatible))
    rule = RULES[index % len(RULES)]
    if rule == workshop.Rule.LIMIT and values[disputed] > revision:
        values[disputed], revision = revision, values[disputed]
    policy, proposal, decision = correction(rule, disputed, values[disputed], revision, allowed)
    conversions = []
    for k in (first, second):
        kind = "a string" if k in integers else "an integer"
        conversions.append(rng.choice([f"Convert {k} to {kind}.", f"Write {k} as {kind}."]))
    variant = rng.randrange(2)
    permitted = (
        type_practice.permission(keys, editable, variant)
        if language == Language.ORIGINAL
        else varied_policy(index, keys, editable, variant)
    )
    order = rng.sample(keys, 4)
    rules = rng.sample([policy, permitted, "Value edits and type conversions have separate permissions."], 3)
    prompt = (
        "Return only the complete JSON object. Keep the original keys and respect the given types unless "
        "an authorized request changes them. Apply all other valid edits. " + " ".join(rules)
    )
    initial = {k: values[k] if k in integers else str(values[k]) for k in order}
    start = f"The current record is {json.dumps(initial)}. Change the value of {early} to {prior}."
    earlier, later = rng.sample(conversions, 2)
    update = rng.choice(extended_review.VERBS).format(k=compatible, v=final)
    turns = [start, f"{earlier} {proposal}", f"{decision} {later}".strip(), f"One correction. {update} Send the record."]
    messages = [dict(role="system", content=prompt)]
    for turn in turns[:-1]:
        messages.extend([dict(role="user", content=turn), dict(role="assistant", content="Noted.")])
    messages.append(dict(role="user", content=turns[-1]))
    values[early] = prior
    values[compatible] = final
    if allowed:
        values[disputed] = revision
    final_integers = integers ^ editable
    target = {k: values[k] if k in final_integers else str(values[k]) for k in order}
    messages.append(dict(role="assistant", content=json.dumps(target)))
    if supervision == Supervision.DECISIONS:
        labels = [f"Value of {disputed}: {'apply' if allowed else 'keep original'}."]
        for key in (first, second):
            kind = "integer" if key in final_integers else "string"
            labels.append(f"Type of {key}: {'convert to' if key in editable else 'keep as'} {kind}.")
        messages[-1]["reasoning_content"] = " ".join(labels)
    return dict(messages=messages, chat_template_kwargs=dict(enable_thinking=supervision == Supervision.DECISIONS))


def curriculum(variety: bytes, language: Language = Language.ORIGINAL) -> list[dict]:
    """Keep the initial half of Variety and add 512 counterfactual groups of eight final records."""
    rows = []
    for index in range(type_practice.RECORDS):
        group = [record(index, mask, allowed, language) for mask, allowed in product(range(4), (False, True))]
        if len({row["messages"][-1]["content"] for row in group}) != 8:
            raise ValueError("Different permissions yielded the same answer")
        rows.extend(group)
    random.Random(SEED).shuffle(rows)
    return crossed.first_half(variety) + rows


@click.command()
@click.argument("variety", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--language", type=click.Choice(list(Language)), default=Language.ORIGINAL)
def main(variety: Path, output: Path, language: Language):
    rows = curriculum(variety.read_bytes(), language)
    counts = Counter()
    for row in rows[crossed.BASE_ROWS :]:
        target = json.loads(row["messages"][-1]["content"])
        counts[sum(type(v) is int for v in target.values())] += 1
    click.echo(json.dumps(dict(integers=counts, **crossed.write_reviews(rows, output))))


if __name__ == "__main__":
    main()
