# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter
from fractions import Fraction
from math import gcd

from .transfer_fractions import derivation, examples
from .transfer_single import Form, numbers


def test_reduction_retains_denominator_for_whole_numbers():
    _, result, factor = derivation("10/15", "*", "9/3")
    assert (result, factor) == ("2/1", 45)
    _, result, factor = derivation("2/10", "+", "1/3")
    assert (result, factor) == ("8/15", 2)


def test_generated_examples_exclude_monitor_values_and_satisfy_exact_cross_products():
    seen = set()
    for item in numbers():
        if item["form"] == Form.FRACTION:
            seen.update(map(Fraction, re.findall(r"[0-9]+/[0-9]+", item["question"])))
            seen.add(Fraction(item["target"]))
    cells = Counter()
    for row in examples():
        user, reply = row["messages"]
        expr = re.search(r"\((\d+)/(\d+)\) ([+*]) \((\d+)/(\d+)\)", user["content"])
        assert expr is not None
        a, b, c, d = (int(expr[i]) for i in (1, 2, 4, 5))
        n, m = map(int, reply["content"].split("/"))
        assert gcd(n, m) == 1 and m > 0
        numerator = a * d + b * c if expr[3] == "+" else a * c
        assert n * b * d == m * numerator
        values = {Fraction(a, b), Fraction(c, d), Fraction(n, m)}
        assert len(values) == 3 and not values & seen
        seen.update(values)
        cells[len(expr[1]), expr[3], m != b * d, user["content"].split()[0]] += 1
    assert len(cells) == 64 and set(cells.values()) == {4}
