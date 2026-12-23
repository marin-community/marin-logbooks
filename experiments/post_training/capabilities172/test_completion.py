# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import completion, progress


def _pass(outcomes: str) -> list[progress.Outcome]:
    return [
        progress.Outcome(key, key, state == "+", False, "length" if state == "?" else "stop", 2, 3)
        for key, state in zip("abcd", outcomes, strict=True)
    ]


def test_completion_averages_crossed_repeats_and_bootstraps_whole_cases():
    # a regresses despite finishing, b recovers from a timeout, c has one
    # right-side win against both an incomplete and a complete left answer.
    left = [_pass("+??+"), _pass("+?-+")]
    right = [_pass("-+++"), _pass("-+-+")]
    result = completion.breakdown(left, right)
    assert result["finished"] == [2, 3, 4, 4]
    assert result["gain"] == 0.125
    assert result["common"]["count_delta"] == -0.75
    assert result["exclusive"]["count_delta"] == 1.25
    assert result["complete"]["n"] == 2
    assert result["complete"]["count_delta"] == -1
    assert result["common"]["interval_95"] == [-0.1875, -0.1875]
    assert result["complete"]["interval_95"] == [-0.5, -0.5]
    alternate = completion.breakdown(left, [list(reversed(rows)) for rows in reversed(right)])
    assert result["common"] == alternate["common"]
    assert result["exclusive"] == alternate["exclusive"]


def test_completion_counts_timeouts_against_either_checkpoint():
    result = completion.breakdown([_pass("++??")], [_pass("??+-")])
    assert result["complete"] == {"n": 0, "count_delta": 0, "interval_95": []}
    assert result["exclusive"]["count_delta"] == -1
    assert result["common"]["count_delta"] == 0
    invalid = progress.Outcome("a", "a", True, False, "length", 1, 1)
    with pytest.raises(ValueError, match="incomplete"):
        completion.breakdown([[invalid]], [[invalid]])
