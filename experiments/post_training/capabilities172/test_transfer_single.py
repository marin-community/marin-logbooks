# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from fractions import Fraction

import pytest

from .transfer_single import Form, numbers, options, solve


@pytest.mark.parametrize(
    "left,op,right,form,expected",
    [
        ("1/9", "+", "5/18", Form.FRACTION, "7/18"),
        ("3/4", "*", "8/3", Form.FRACTION, "2/1"),
        ("1.25", "*", "8.0", Form.DECIMAL, "10.0"),
        ("9.99e+8", "+", "1.00e+6", Form.SCIENTIFIC, "1.0e9"),
        ("1.23e+7", "*", "4.56e+8", Form.SCIENTIFIC, "5.6088e15"),
        ("9999999999", "*", "9999999999", Form.INTEGER, "99999999980000000001"),
    ],
)
def test_exact_numeric_formats(left, op, right, form, expected):
    assert solve(left, right, op, form) == expected


def test_rendered_numeric_exercises_preserve_both_operands_and_hide_labels():
    for i, row in enumerate(numbers()):
        request = options(row, i)
        (message,) = request["messages"]
        left, op, right = re.match(r"Compute \(([^)]+)\) ([+*]) \(([^)]+)\)", message["content"]).groups()
        x, y = Fraction(left), Fraction(right)
        assert Fraction(row["target"]) == (x * y if op == "*" else x + y)
        assert request == options({**row, "target": "hidden"}, i)
