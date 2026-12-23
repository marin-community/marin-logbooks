# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import progress


def test_reviewer_regression_counts_only_directly_comparable_problems():
    good = progress.Outcome("a", "math", True, False, "stop", 12, 32)
    miss = progress.Outcome("b", "math", False, False, "stop", 11, 42)
    late = progress.Outcome("c", "math", True, False, "stop", 10, 11)
    neutral = [good, miss, late]
    wrong = [
        replace(miss, correct=True),
        replace(late, correct=False, finish="length"),
        replace(good, correct=False, distractor=True),
    ]
    panels = {"neutral": neutral, "override": wrong}
    report = progress.describe(panels)
    delta = report["override"]["from_neutral"]
    assert (delta["wins"], delta["losses"], delta["lost_to_distractor"], delta["lost_to_length"]) == (1, 2, 1, 1)
    assert report["joint"]["correct"] == 0
    assert report["joint"]["response_tokens"] == 2 * (32 + 42 + 11)
    with pytest.raises(ValueError, match="Incomplete"):
        progress.all_pass({"neutral": neutral, "override": wrong[1:]})
    with pytest.raises(ValueError, match="Duplicate"):
        progress.paired([good, good], [good])


def test_optimizer_summary_excludes_prefetch_and_keeps_length_stops():
    rows = [
        dict(
            phase="train",
            batch=1 if group < 128 else None,
            native_uid=group,
            policy_step=0,
            task_id=f"train-{group}-neutral",
            exact_and_normal_stop=(sample == 0 and group < 20),
            finish="length" if sample == 3 else "stop",
            prompt_tokens=10,
            response_tokens=32,
            domain="lookup",
        )
        for group in range(136)
        for sample in range(4)
    ]
    report = progress.practice_counts(rows)
    assert report["all"]["groups"] == 128
    assert report["all"]["mixed"] == 20
    assert report["all"]["no_pass"] == 108
    assert report["variants"]["neutral"]["length"] == 128
    assert report["domains"]["lookup"]["response_tokens"] == 128 * 4 * 32
    with pytest.raises(ValueError, match="four samples"):
        progress.practice_counts(rows[1:])
