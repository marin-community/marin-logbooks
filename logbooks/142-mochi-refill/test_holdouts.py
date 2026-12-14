# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .holdouts import counts


def attempts(group, task):
    return [dict(group_id=group, task_id=task, repetition_index=i) for i in range(8)]


def test_exposure_uses_consumed_groups_and_collapses_retries():
    records = attempts("a", "p") + attempts("a", "p") + attempts("b", "q") + attempts("c", "p") + attempts("d", "s")
    seen = counts({"a": "x", "b": "y", "c": "x"}, records, {"p": "x", "q": "y", "s": "y"}, {"p", "s"})
    assert seen == dict(consumed=3, hits=2, unique=1, by_family={"x": 2})


def test_exposure_requires_eight_samples_from_the_same_task():
    rows = attempts("a", "p")
    for records in [rows[:-1], rows + attempts("a", "q"), attempts("a", "s")]:
        with pytest.raises(AssertionError):
            counts({"a": "x"}, records, {"p": "x", "q": "x", "s": "y"}, set())
