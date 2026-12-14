# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .outcomes import consumed_times


def test_consumed_times_join_retries_and_identify_missing_clocks():
    timings = [(0, 5, int(i == 0)) for i in range(8)]
    events = [["commit", 6, 1, "a", "uid", 30, timings]]
    rows = []
    for i in range(8):
        for retry in range(2 if i == 0 else 1):
            metrics = [{"name": "timing/attempt", "value": 2}, {"name": "setup_completed", "value": 1}]
            rows.append(
                dict(
                    group_id="a",
                    repetition_index=i,
                    retry_index=retry,
                    finished_at_ms=4900 if i or retry else 2100,
                    metrics=metrics if i < 7 else [],
                )
            )
    report = consumed_times(events, {"a": 1}, {"a": "calibforge"}, rows[::-1])["calibforge"]
    assert report["counts"] == dict(responses=8, attempts=9, missing_inner_clock=1, setup_observed=8, setup_completed=8)
    assert report["outside_attempts_s"] == dict(n=7, total=19, p50=3, p95=3)
    assert report["after_last_attempt_s"]["p95"] == pytest.approx(0.1)
    with pytest.raises(AssertionError):
        consumed_times(events, {"a": 1}, {"a": "calibforge"}, rows[1:])
