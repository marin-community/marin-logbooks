# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter
from fractions import Fraction
from math import gcd

from . import transfer_development, transfer_fractions, transfer_single


def test_fresh_values_and_exact_arithmetic_across_reduction_strata():
    seen = set()
    for row in transfer_fractions.examples():
        question, reply = row["messages"]
        seen.update(map(Fraction, re.findall(r"\d+/\d+", question["content"])))
        seen.add(Fraction(reply["content"]))
    for row in transfer_single.numbers():
        if row["form"] == transfer_single.Form.FRACTION:
            seen.update(map(Fraction, re.findall(r"\d+/\d+", row["question"])))
            seen.add(Fraction(row["target"]))
    cells = Counter()
    for case in transfer_development.fractions():
        expr = re.search(r"\((\d+)/(\d+)\) ([+*]) \((\d+)/(\d+)\)", case["question"])
        assert expr
        a, b, c, d = (int(expr[i]) for i in (1, 2, 4, 5))
        n = a * d + b * c if expr[3] == "+" else a * c
        factor = gcd(n, b * d)
        assert case["target"] == f"{n//factor}/{b*d//factor}"
        for value in (Fraction(a, b), Fraction(c, d), Fraction(n, b * d)):
            assert value not in seen
            seen.add(value)
        cells[len(expr[1]), expr[3], factor > 1] += 1
    assert cells == {(width, op, reduce): 2 for width in (4, 6, 8, 10) for op in ("+", "*") for reduce in (False, True)}
