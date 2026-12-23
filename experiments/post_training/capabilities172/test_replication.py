# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import progress, replication


def _run(correct: str, timeouts: str = "") -> list[progress.Outcome]:
    return [progress.Outcome(k, k, k in correct, False, "length" if k in timeouts else "stop", 1, 5) for k in "abc"]


def test_replicates_resample_whole_cases_and_keep_mixed_directions():
    # Each stratum has one question, so resampling complete cases leaves the gain unchanged.
    left = [_run("a", "bc"), _run("ac", "b")]
    right = [list(reversed(_run("bc"))), _run("bc")]
    result = replication.contrast(left, right)
    assert result["movements"] == {"0/2": 1, "1/2": 1, "2/0": 1}
    assert result["correct"] == [1, 2, 2, 2]
    assert result["gain"] == pytest.approx(1 / 6)
    assert result["interval_95"] == pytest.approx([1 / 6, 1 / 6])
    assert result["stable_gains_by_prior_nonstops"] == {2: 1}


def test_replicates_do_not_drop_different_or_missing_questions():
    with pytest.raises(ValueError, match="question panels"):
        replication.contrast([_run("abc"), _run("abc")], [_run("a"), _run("b")[:-1]])
    with pytest.raises(ValueError, match="matched"):
        replication.contrast([_run("abc")], [_run("abc"), _run("abc")])
