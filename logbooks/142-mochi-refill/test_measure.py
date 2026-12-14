# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import pytest

from .measure import audit_events, publication, quantile, response_records, response_time, stratify


def test_age_and_loss_are_weighted_by_tokens():
    one = dict(uid="x", length=3, bins={"1": [2, 0, 1, 1, 1, 1], "0": [1, 0, 0, 0, 0, 0]})
    times = [(1, 2, 0)] * 8
    facts = dict(response=[3] * 8, loss=[3] * 8, stamped=[3] * 8, graded=[True] * 8, reward=[1.0] * 8)
    events = [
        ("published", 0, 1),
        ("lease", 0, 1, "a", "f", 1),
        ("lease", 0, 1, "b", "f", 2),
        ("commit", 2, 1, "a", "x", 24, times, [("graded", "verified", "stop", None)] * 8, facts),
        ("accept", 2, 1, "a", 2),
        ("published", 3, 2),
        ("dispose", 4, 2, "a", "consumed", 2),
    ]
    snap = dict(events=events, active=["b"], ready=[], rows=[one] * 8)
    leases, groups, _, occupancy = audit_events([snap], {"f": 1}, 2, 1)
    assert occupancy["outstanding_max"] == 2
    rows = list(response_records(snap, groups[2], 2))
    report = stratify(leases, rows)
    assert report["all"]["groups"]["statuses"]["active"]["groups"] == 1
    assert report["f"]["groups"]["commit_to_use_s"]["p50"] == 2
    assert report["f"]["trained"]["outcomes"]["grade"] == {"graded": 8}
    assert report["all"]["trained"]["loss_tokens"] == 24
    assert report["all"]["trained"]["clip_fraction"] == 1 / 3
    assert report["f/1-1024"]["trained"]["by_age"][1]["n"] == 16
    assert quantile(Counter({0: 950, 9: 50}), 0.95) == 0
    assert quantile(Counter({0: 950, 9: 50}), 0.99) == 9
    occupancy = response_time(leases, 0, 4, 16)
    assert (occupancy["occupancy_lower"], occupancy["occupancy_upper"]) == (1 / 8, 5 / 8)
    with pytest.raises(AssertionError):
        audit_events([snap], {"f": 1}, 2, 0)
    with pytest.raises(AssertionError):
        audit_events([snap], {"f": 2}, 2, 1)
    with pytest.raises(AssertionError):
        audit_events([snap], {"f": 1}, 1, 1)


def test_retry_and_unusable_groups():
    times = [(1, 2, int(i == 0)) for i in range(8)]
    events = [
        ("published", 0, 1),
        ("lease", 0, 1, "a", "f", 1),
        ("published", 1, 2),
        ("commit", 2, 2, "a", "x", 24, times, None),
        ("dispose", 2, 2, "a", "stale", 2),
        ("lease", 2, 2, "b", "f", 2),
        ("commit", 3, 2, "b", "x", 24, times, None),
        ("dispose", 3, 2, "b", "missing", 2),
    ]
    leases, *_ = audit_events([dict(events=events, active=[], ready=[])], {"f": 1}, 1, 0)
    report = stratify(leases, [])["f/unknown"]["groups"]["statuses"]
    assert report["stale"]["known_loss_groups"] == 0
    assert report["missing"]["committed_retries"] == report["missing"]["internal_retries"] == 1


def test_verify_fanout():
    metrics = {
        "timing/expert_block_sync/verified_" + key: v for key, v in dict(receivers=576, trainers=64, version=4).items()
    }
    assert publication(metrics, 4, 576) == 576
    with pytest.raises(AssertionError):
        publication(metrics, 5, 576)
    with pytest.raises(AssertionError):
        publication(metrics, 4, 128)
