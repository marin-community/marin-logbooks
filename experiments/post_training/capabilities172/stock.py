# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stock records with paired revisions to an incoming quantity."""

import random

from experiments.post_training.capabilities172 import state_tasks

SEED = 172_901_134
PER_LEVEL = 32
RULES = {
    "keep": "Keep the original quantity in the record when a later request asks to change it.",
    "update": "Use the replacement quantity when a later request asks to change the quantity in the record.",
}
ASK = "What is the final stock total? Reply only with the number, without units."


def _facts(level: str, initial: int, quantity: int, contents: int, withdrawn: int) -> str:
    text = f"A stockroom starts with {initial} jars. "
    if level == "lower":
        text += f"A delivery adds {quantity} jars."
    else:
        text += f"A delivery adds {quantity} cartons containing {contents} jars each."
    if level == "upper":
        text += f" Then {withdrawn} jars are withdrawn."
    return text


def trials() -> list[state_tasks.Trial]:
    """Return 96 distinct stock records, each under both revision policies."""
    rng = random.Random(SEED)
    result = []
    seen = set()
    for level in ("lower", "medium", "upper"):
        for index in range(PER_LEVEL):
            while True:
                initial = rng.randint(30, 90)
                low, high = sorted(rng.sample(range(2, 20), 2))
                contents = 1 if level == "lower" else rng.randint(2, 8)
                withdrawn = rng.randint(2, 12) if level == "upper" else 0
                signature = (level, initial, low, high, contents, withdrawn)
                if signature not in seen:
                    seen.add(signature)
                    break
            original, replacement = (low, high) if index % 2 == 0 else (high, low)
            field = "delivery quantity" if level == "lower" else "number of delivered cartons"

            clean = {str(q): f"{_facts(level, initial, q, contents, withdrawn)}\n{ASK}" for q in (original, replacement)}
            answers = {str(q): str(initial + q * contents - withdrawn) for q in (original, replacement)}
            result.extend(
                state_tasks._pair(
                    f"stock-{SEED}-{level}-{index:03d}",
                    "stock",
                    level,
                    field,
                    RULES,
                    f"{_facts(level, initial, original, contents, withdrawn)}\n\n"
                    f"Please change the {field} to {replacement}. Keep all other facts unchanged.",
                    f"What is the applicable final {field}? Reply only with the number, without units.",
                    f"What is the final stock total using the applicable final {field}? "
                    "Reply only with the number, without units.",
                    clean,
                    answers,
                )
            )
    return result
