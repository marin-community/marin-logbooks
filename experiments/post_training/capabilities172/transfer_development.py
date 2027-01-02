# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh fraction development cases for the mixed Snowball pilot."""

import random
import re
from fractions import Fraction

from . import transfer_fractions, transfer_single
from .transfer_single import Form

SEED = 172011100
PER_CELL = 2


def fractions() -> list[dict]:
    """Separate operand and result values from supervision and the first diagnostic."""
    texts = [message["content"] for row in transfer_fractions.examples() for message in row["messages"]]
    for row in transfer_single.numbers():
        if row["form"] == Form.FRACTION:
            texts.extend((row["question"], row["target"]))
    used = {Fraction(literal) for text in texts for literal in re.findall(r"\d+/\d+", text)}
    rng = random.Random(SEED)
    cases = []
    for width in transfer_single.WIDTHS:
        for op in ("+", "*"):
            remaining = {False: PER_CELL, True: PER_CELL}
            for _ in range(1000):
                left, right = transfer_single.operands(rng, width, Form.FRACTION)
                target = transfer_single.solve(left, right, op, Form.FRACTION)
                values = {Fraction(left), Fraction(right), Fraction(target)}
                denominator = int(left.split("/")[1]) * int(right.split("/")[1])
                reducible = Fraction(target).denominator != denominator
                if not remaining[reducible] or len(values) != 3 or values & used:
                    continue
                question = (
                    f"What is ({left}) {op} ({right})? "
                    "Express your result in lowest terms using a slash between numerator and denominator."
                )
                cases.append(dict(family="numerical", form=Form.FRACTION, question=question, target=target))
                used.update(values)
                remaining[reducible] -= 1
                if not any(remaining.values()):
                    break
            else:
                raise ValueError("Incomplete fraction development panel")
    rng.shuffle(cases)
    return cases
