# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score visible single-turn practice answers separately from generation and boundary accounting."""

import re
import runpy
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from taskcompendium.importers.evalchemy.scorers.choices import extract_mmlu_answer

from .breadth import checked
from .release_meter import Usage
from .transfer_single import Form

# Evalchemy c1d5c62c, eval/chat_benchmarks/NUPA-Loose/scorer.py
NUPA_SHA = "fc736d7e106025a062d2ec1da5ddebaed55029b51027f77c658b9ad2bcdd562d"
# Bound decimal conversion and exponent expansion on untrusted completions.
NUMBER = re.compile(r"[+-]?(?:[0-9]+/[1-9][0-9]*|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?)")
MAX_LITERAL = 128


class NumberScore(Protocol):
    exact_match: float
    format_valid: float


Scorer = Callable[[str, str, str], NumberScore]


@dataclass(frozen=True)
class Grade:
    """The signed-value diagnostic is undefined for nonnumeric or nonliteral answers."""

    extracted: bool
    correct: bool
    literal: bool
    signed_equal: bool | None


def load_nupa(path: Path) -> Scorer:
    """Use the pinned evaluation source, including its repeated-reference recovery."""
    return runpy.run_path(str(checked(path, NUPA_SHA)))["score_prediction"]


def signed_equal(answer: str, target: str) -> bool | None:
    """Compare one bounded, bare number with the reference using exact rational arithmetic."""
    if len(answer) > MAX_LITERAL or not NUMBER.fullmatch(answer):
        return None
    return Fraction(answer) == Fraction(target)


def grade(row: dict, visible: str, finish: str, usage: Usage, scorer: Scorer | None) -> Grade:
    """Require a completed visible answer, then measure source extraction and literal agreement."""
    if usage.requests != 1:
        raise ValueError("Expected single-turn usage")
    answer = visible.strip()
    if finish != "stop" or usage.cutoffs or usage.malformed or usage.unclosed or not answer:
        return Grade(False, False, False, None)
    target = row["target"]
    if row["family"] == "knowledge" and row["form"] == "ABCD" and target in {"A", "B", "C", "D"}:
        choice = extract_mmlu_answer(answer)
        return Grade(choice is not None, choice == target, answer == target, None)
    if row["family"] == "numerical" and scorer is not None:
        score = scorer(answer, target, Form(row["form"]).value)
        return Grade(bool(score.format_valid), bool(score.exact_match), answer == target, signed_equal(answer, target))
    raise ValueError("Unexpected single-turn task")
