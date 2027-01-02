# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .release_meter import END_THINK, START_THINK, count_output
from .transfer_grade import Grade, grade, load_nupa, signed_equal

SCIENCE = {"family": "knowledge", "form": "ABCD", "target": "B"}


@pytest.mark.parametrize(
    "answer,target,equal",
    [
        ("1.2e-5", "1.2e5", False),
        ("-9", "9", False),
        ("1.20E+5", "1.2e5", True),
        ("14/22", "7/11", True),
        ("1.0000000000000000001", "1.0", False),
        ("1/0", "1", None),
        ("3 3", "3", None),
        ("1e999999999", "1", None),
        ("3" * 10000, "3", None),
    ],
)
def test_signed_diagnostic_is_exact_and_bounded(answer, target, equal):
    assert signed_equal(answer, target) is equal


@pytest.mark.parametrize(
    "answer,expected",
    [
        (" B\n", Grade(True, True, True, None)),
        ("Answer: D. The answer is (b).", Grade(True, True, False, None)),
        ("The answer is A. The answer is B.", Grade(True, False, False, None)),
        ("A or B", Grade(True, True, False, None)),
        ("b", Grade(False, False, False, None)),
        ("J", Grade(True, False, False, None)),
    ],
)
def test_first_answer_marker_precedes_standalone_fallback(answer, expected):
    assert grade(SCIENCE, answer, "stop", count_output([50], "stop"), None) == expected


@pytest.mark.parametrize(
    "tokens,finish",
    [
        ([START_THINK, 50], "stop"),
        ([END_THINK, 50], "stop"),
        ([START_THINK, START_THINK, END_THINK, 50], "stop"),
        ([50], "length"),
        ([50], "tool_calls"),
    ],
)
def test_failed_generation_cannot_win_on_a_visible_letter(tokens, finish):
    assert not grade(SCIENCE, "B", finish, count_output(tokens, finish), None).correct


def test_unverified_scorer_cannot_run(tmp_path):
    source = tmp_path / "scorer.py"
    source.write_text("raise RuntimeError('executed')")
    with pytest.raises(ValueError, match="Unexpected input"):
        load_nupa(source)
