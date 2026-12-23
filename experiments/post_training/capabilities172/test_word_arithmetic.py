# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import ast
import operator
import re
from collections import Counter
from collections.abc import Callable
from fractions import Fraction

import pytest

from experiments.post_training.capabilities172 import word_arithmetic


def arithmetic(text: str) -> Fraction:
    """Interpret only integer literals and four arithmetic operators."""
    ops: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Unexpected expression")

    return visit(ast.parse(text.removeprefix("Calculate: "), mode="eval").body)


def story_answer(domain: str, story: str) -> int:
    """Independent reference based on numbers in their stated order in the story."""
    values = list(map(int, re.findall(r"\d+", story)))
    if domain == "inventory":
        start, received, used = values
        return start + received - used
    if domain == "prices":
        price, quantity, fee = values
        return price * quantity + fee
    if domain == "elapsed":
        hours, minutes, pause = values
        return hours * 60 + minutes - pause
    if domain == "packing":
        crates, per_crate, extra, box = values
        assert (crates * per_crate + extra) % box == 0
        return (crates * per_crate + extra) // box
    if domain == "fraction":
        total, numerator, denominator, extra = values
        assert total * numerator % denominator == 0
        return total * numerator // denominator + extra
    if domain == "travel":
        trips, outward, back = values
        return trips * (outward + back)
    if domain == "repacking":
        total, used, box = values
        assert (total - used) % box == 0
        return (total - used) // box
    if domain == "sessions":
        count, duration, gap = values
        return count * duration + (count - 1) * gap
    raise ValueError(domain)


@pytest.mark.parametrize("seed", [7, 172, 314159])
def test_paired_stories_and_expressions_agree_and_change_one_operand(seed):
    problems = word_arithmetic.problems(seed)
    assert len(problems) == 128
    assert set(Counter(p.domain for p in problems).values()) == {16}
    assert len({p.case_id for p in problems}) == 128
    assert len({world.story for p in problems for world in (p.original, p.changed)}) == 256
    assert len({world.expression for p in problems for world in (p.original, p.changed)}) == 256
    for problem in problems:
        before, after = problem.original, problem.changed
        assert re.split(r"\d+", before.story) == re.split(r"\d+", after.story)
        old_numbers = re.findall(r"\d+", before.story)
        new_numbers = re.findall(r"\d+", after.story)
        assert len(old_numbers) == len(new_numbers)
        assert sum(a != b for a, b in zip(old_numbers, new_numbers, strict=True)) == 1
        assert before.answer != after.answer
        for world in (before, after):
            assert re.fullmatch(r"\d+", world.answer)
            expected = int(world.answer)
            assert arithmetic(world.expression) == expected
            assert story_answer(problem.domain, world.story) == expected


def test_seed_reproducible_and_changes_generated_content():
    assert word_arithmetic.problems(31) == word_arithmetic.problems(31)
    assert word_arithmetic.problems(31)[0].original.story != word_arithmetic.problems(32)[0].original.story
