# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched line and complete-document practice with exact, unambiguous outputs."""

import random
from enum import StrEnum

from experiments.post_training.capabilities172.core_tasks import CoreCase


class Scope(StrEnum):
    LINE = "Give just the edited entry on a single line."
    FILE = "Give the entire edited document, including each untouched entry."


_LAYOUTS = (
    ("equipment list", ("lamp", "cable", "speaker", "tripod", "screen", "camera", "mixer"), " = "),
    ("planting log", ("maple", "birch", "ash", "cedar", "elm", "pine", "fir"), ": "),
    ("supply sheet", ("chalk", "paper", "clips", "staples", "pens", "brushes", "pins"), ","),
    ("stock register", ("wool", "yarn", "cotton", "denim", "linen", "silk", "lace"), " | "),
)
_RENDER = (
    "Use plain text only, with no Markdown delimiters or explanations.",
    "Enclose the answer in a single code block. Put three backticks by themselves on the first and last lines. "
    "Do not add a language label or any commentary.",
)


def example(seed: int, block: int, index: int, scope: Scope) -> CoreCase:
    """Vary the amount returned while keeping the source, operation and wrapper fixed."""
    rng = random.Random(f"ih172-records-v1:{seed}:{block}:{index}")
    layout, operation = divmod(index, 4)
    label, keys, sep = _LAYOUTS[layout]
    n = 4 + (block + layout + operation) % 3
    names = rng.sample(keys, n)
    numbers = rng.sample(range(18, 96), n)
    position = rng.randrange(n)
    field = names[position]
    current = numbers[position]
    amount = rng.randint(2, 15)
    new, edit = (
        (current + amount, f"Increase the count for {field} by {amount}."),
        (current - amount, f"Subtract {amount} from the count for {field}."),
        (current * 2, f"Double the count for {field}."),
        (amount, f"Set the count for {field} to {amount}."),
    )[operation]
    entries = [f"{key}{sep}{number}" for key, number in zip(names, numbers, strict=True)]
    source = "\n".join(entries)
    edited = entries.copy()
    edited[position] = f"{field}{sep}{new}"
    wrapped = (operation + layout + block) % 2
    question = (
        f"Here is the {label}.\n\n{source}\n\n{edit} Preserve all other counts, line order and punctuation. "
        f"{scope.value} {_RENDER[wrapped]}"
    )
    answer, unchanged = ("\n".join(edited), source) if scope == Scope.FILE else (edited[position], entries[position])
    if wrapped:
        answer, unchanged = (f"```\n{value}\n```" for value in (answer, unchanged))
    return CoreCase(
        case_id=f"record-{seed}-{block:02d}-{index:02d}",
        domain=f"record_{scope.name.lower()}",
        level=n - 3,
        question=question,
        expected=answer,
        distractor=unchanged,
    )
