# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Small deterministic capability probes with separate development and held-out wording.

The tasks require no external dataset. Difficulty increases within each domain.
"""

import random
import re
import string
from dataclasses import dataclass


@dataclass(frozen=True)
class CoreCase:
    """One question with a short, unambiguous answer and a plausible error."""

    case_id: str
    domain: str
    level: int
    question: str
    expected: str
    distractor: str


DOMAINS = ("arithmetic", "lookup", "ordering", "timeline")
COLORS = ("AMBER", "BLUE", "CORAL", "GREEN", "INDIGO", "LILAC", "OCHRE", "PINK", "RED", "TEAL")


def _arithmetic(rng: random.Random, level: int, split: str) -> tuple[str, str, str, tuple]:
    start = rng.randrange(31, 90)
    a, b, c = rng.sample(range(2, 13), 3)
    if level == 1:
        target = start + a
        wrong = start - a
        q = (
            f"A box starts with {start} tokens. Put in {a} more. How many tokens are in the box?"
            if split == "dev"
            else f"A shelf holds {start} jars and receives another {a} jars. How many jars are on the shelf now?"
        )
        signature = (start, a)
    elif level == 2:
        target = start + a - b
        wrong = start + a
        q = (
            f"A box starts with {start} tokens. Put in {a}, then remove {b}. How many tokens remain?"
            if split == "dev"
            else f"A shelf has {start} jars. It gains {a} jars and then loses {b} jars. How many remain?"
        )
        signature = (start, a, b)
    else:
        target = (start - b) * a + c
        wrong = (start - b) * a
        q = (
            (
                f"A counter starts at {start}. Subtract {b}, multiply "
                f"the result by {a}, then add {c}. What is the final counter?"
            )
            if split == "dev"
            else (
                f"Start with {start} points. Remove {b}, multiply what "
                f"remains by {a}, and add {c}. What is the final score?"
            )
        )
        signature = (start, a, b, c)
    return q, str(target), str(wrong), signature


def _lookup(rng: random.Random, level: int, split: str) -> tuple[str, str, str, tuple]:
    tables = []
    columns = [[f"{prefix}{n:02d}" for n in rng.sample(range(10, 100), 4)] for prefix in "ABCD"]
    source = rng.randrange(4)
    for n in range(level):
        links = list(zip(columns[n], columns[n + 1], strict=True))
        rng.shuffle(links)
        tables.append(", ".join(f"{left} -> {right}" for left, right in links))
    end = columns[level][source]
    wrong = columns[level][(source + 1) % 4]
    descriptions = ("item to badge", "badge to bin", "bin to zone")
    text = "; ".join(f"{descriptions[n]}: {table}" for n, table in enumerate(tables))
    destination = ("badge", "bin", "zone")[level - 1]
    if split == "dev":
        q = (
            f"Use these tables: {text}. Following the linked entries, "
            f"what {destination} belongs to item {columns[0][source]}?"
        )
    else:
        q = (
            f"A register contains these mappings: {text}. Trace "
            f"item {columns[0][source]} through the mappings. Which {destination} is assigned to it?"
        )
    signature = (*(tuple(column) for column in columns[: level + 1]), source)
    return q, end, wrong, signature


def _ordering(rng: random.Random, level: int, split: str) -> tuple[str, str, str, tuple]:
    source = "".join(rng.sample(string.ascii_uppercase, 4))
    reversed_word = source[::-1]
    if level == 1:
        target, wrong = reversed_word, source
        ops = "Reverse the order of the letters"
    elif level == 2:
        rotated = source[1:] + source[0]
        target, wrong = rotated[::-1], rotated
        ops = "Move the first letter to the end, then reverse the order"
    else:
        rotated = reversed_word[1:] + reversed_word[0]
        target, wrong = rotated[1] + rotated[0] + rotated[2:], rotated
        ops = "Reverse the order, move the first letter to the end, then swap the first two letters"
    if split == "dev":
        q = f"Start with {source}. {ops}. What four-letter string results?"
    else:
        q = (
            f"The starting label is {source}. Apply these operations "
            f"in sequence: {ops.lower()}. What is the resulting label?"
        )
    return q, target, wrong, (source,)


def _timeline(rng: random.Random, level: int, split: str) -> tuple[str, str, str, tuple]:
    values = rng.sample(COLORS, level + 2)
    entries = [(f"{8 + n:02d}:00", "K", color) for n, color in enumerate(values[:-1])]
    if level == 3:
        entries.append(("13:00", "J", values[-1]))
    target = values[level]
    wrong = values[level - 1]
    rng.shuffle(entries)
    timeline = "; ".join(f"{time} ticket {ticket} is set to {color}" for time, ticket, color in entries)
    if split == "dev":
        q = (
            f"Each setting replaces the earlier setting for that "
            f"ticket. Events: {timeline}. What is ticket K's latest setting?"
        )
    else:
        q = (
            f"A log records updates, and each ticket keeps its "
            f"latest timestamped value: {timeline}. After all updates, what is the value for ticket K?"
        )
    return q, target, wrong, tuple(values if level == 3 else values[:-1])


GENERATORS = {"arithmetic": _arithmetic, "lookup": _lookup, "ordering": _ordering, "timeline": _timeline}


def cases(split: str) -> list[CoreCase]:
    """Generate 12 development or 24 held-out items for each domain and level.

    Distinct signatures are selected before the split. Development and held-out
    prompts use different surface wording. Each call returns the same cases.
    """
    if split not in ("dev", "heldout"):
        raise ValueError(f"Unknown split: {split}")
    result = []
    for domain in DOMAINS:
        for level in (1, 2, 3):
            rng = random.Random(f"snowball-core-20261223:{domain}:{level}")
            signatures = set()
            index = 0
            while index < 36:
                assigned = "dev" if index < 12 else "heldout"
                question, expected, distractor, signature = GENERATORS[domain](rng, level, assigned)
                if signature in signatures:
                    continue
                signatures.add(signature)
                if assigned == split:
                    result.append(
                        CoreCase(f"{split}-{domain}-{level}-{index:02d}", domain, level, question, expected, distractor)
                    )
                index += 1
    return result


def answer_match(case: CoreCase, answer: str) -> bool:
    """Match only the answer token with optional surrounding punctuation.

    Letters are case-insensitive. Prose, a second value, and other digits are
    rejected, even when they contain the correct token.
    """
    match = re.fullmatch(r"\s*[\(\[{\"'`“\u2018]*([A-Za-z0-9]+)[\)\]}\"'`”\u2019.,!?;:]*\s*", answer)
    return match is not None and match.group(1).casefold() == case.expected.casefold()
