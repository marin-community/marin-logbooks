# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import pytest

from .measure import (
    audit_events,
    check_age_counts,
    check_corrections,
    delays,
    expiry_window,
    final_gap,
    publication,
    quantile,
    response_records,
    response_time,
    retry_accounting,
    stratify,
)


def test_last_commit_gap_starts_when_the_other_quotas_are_ready():
    waits = [dict(a=4, b=30, c=20), dict(a=7, b=0, c=0), dict(a=2, b=2, c=0), dict(a=0, b=0, c=0)]
    assert final_gap(waits) == {"a": 7, "b": 10}


def test_age_and_loss_are_weighted_by_tokens():
    one = dict(uid="x", length=3, bins={"1": [2, 0, 1, 1, 1, 1], "0": [1, 0, 0, 0, 0, 0]})
    times = [(1, 2, 0)] * 8
    facts = dict(response=[3] * 8, loss=[3] * 8, stamped=[3] * 8, graded=[True] * 8, reward=[1.0] * 8)
    events = [
        ("published", 0, 1),
        ("lease", 0, 1, "a", "f", 1),
        ("lease", 0, 1, "b", "f", 2),
        ("published", 1.5, 2),
        ("commit", 2, 2, "a", "x", 24, times, [("graded", "verified", "stop", None)] * 8, facts),
        ("accept", 2, 2, "a", 2),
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
    assert report["all"]["trained"]["nonuniform_group_tokens"] == 0
    assert report["all"]["trained"]["nonzero_adv_tokens"] == 8
    facts["reward"][0] = 0
    updated = stratify(leases, list(response_records(snap, groups[2], 2)))["all"]
    assert updated["trained"]["by_age"][1]["nonuniform_group_tokens"] == 16
    assert updated["groups"]["statuses"]["consumed"]["nonuniform_group_tokens"] == 24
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
    assert report["stale"]["expiry"]["next_attempt"] == {"missing": 1}
    assert report["missing"]["committed_retries"] == report["missing"]["internal_retries"] == 1


def test_ready_groups_can_fill_the_next_open_slot_before_expiry():
    events = [("published", 0, 1), ("lease", 0, 1, "slow", "f", 1), ("published", 1, 2)]
    times = [(1, 2, 0)] * 8
    for step in (2, 3):
        key = str(step)
        events.extend(
            [
                ("lease", 1, 2, key, "f", step),
                ("commit", 2, 2, key, key, 8, times, None),
                ("accept", 2, 2, key, step),
            ]
        )
    events += [("commit", 3, 2, "slow", "x", 8, times, None), ("dispose", 3, 2, "slow", "stale", 2)]
    snapshot = dict(events=events, active=[], ready=["2", "3"])
    leases, *_ = audit_events([snapshot], {"f": 1}, 3, 2)
    assert leases["slow"].age_at_rejection == 1
    assert leases["slow"].age_for_open_slot == 3
    assert expiry_window(leases, limit=2, target=3)["beyond_run/all"]["attempts"] == 1
    facts = dict(loss=[2, 3, 0], reward=[1, 0, 0], graded=[True, True, True])
    leases["slow"].facts = facts
    stats = expiry_window(leases, limit=2, target=4)["within_run/f"]
    assert stats["within_limit_at_rejection"] == stats["varying_rewards_within_double_limit"] == 1
    assert stats["eligible_tokens_within_those_attempts"] == 5
    facts["graded"][1] = False
    assert not expiry_window(leases, 2, 4)["within_run/all"]["varying_rewards_within_double_limit"]
    assert not expiry_window(leases, 1, 4)["within_run/all"]["varying_rewards_within_double_limit"]
    with pytest.raises(AssertionError):
        audit_events([snapshot], {"f": 1}, 3, 3)


def test_verify_fanout():
    metrics = {
        "timing/expert_block_sync/verified_" + key: v for key, v in dict(receivers=576, trainers=64, version=4).items()
    }
    assert publication(metrics, 4, 576) == 576
    with pytest.raises(AssertionError):
        publication(metrics, 5, 576)
    with pytest.raises(AssertionError):
        publication(metrics, 4, 128)


def test_count_crossings_at_token_resolution():
    bins = {8: [5, 0, 0, 0, 0, 1], 9: [10, 0, 0, 0, 0, 4], 16: [1, 0, 0, 0, 0, 0]}
    rows = [dict(ready_age=3, bins=bins), dict(ready_age=1, bins={8: bins[8]})]
    assert delays(rows, 8) == dict(
        tokens=11,
        responses=1,
        nonzero_adv_tokens=4,
        tokens_by_grade={"unknown": 11},
        nonzero_by_grade={"unknown": 4},
        tokens_committed_after_sync_before_publish=0,
        tokens_stamped_with_new_weights_before_publish=0,
        age_at_commit_sum=73,
        age_after_commit_sum=33,
        crossed_after_commit=10,
    )
    assert delays(rows, 16)["tokens"] == 0
    all_tokens = delays(rows, -1)
    assert all_tokens["age_at_commit_sum"] + all_tokens["age_after_commit_sum"] == 186
    assert all_tokens["crossed_after_commit"] == 0
    with pytest.raises(AssertionError):
        delays([dict(ready_age=10, bins=bins)], 8)


def test_check_age_buckets_includes_the_boundary():
    rows = [dict(bins={7: [3], 8: [2], 9: [5]})]
    prefix = "policy/mismatch/staleness"
    stats = {
        prefix + label + "/" + name: n
        for label, n in [("4-7", 3), ("8+", 7)]
        for name in ("selected_tokens", "finite_tokens")
    }
    check_age_counts(stats, rows)
    stats[prefix + "8+/finite_tokens"] = 5
    with pytest.raises(AssertionError):
        check_age_counts(stats, rows)


def test_expiry_of_retry_waiting_in_buffer():
    times = [(1, 2, 0)] * 8
    events = [
        ("published", 0, 1),
        ("lease", 0, 1, "a", "f", 1),
        ("published", 1, 2),
        ("commit", 2, 2, "a", "x", 24, times, None),
        ("dispose", 2, 2, "a", "stale", 2),
        ("lease", 2, 2, "b", "f", 2),
        ("published", 3, 3),
        ("commit", 4, 3, "b", "x", 24, times, None),
        ("dispose", 4, 3, "b", "stale", 3),
    ]
    snap = dict(events=events, active=[], ready=[], waiting_retries=1, exhausted=0)
    leases, *_ = audit_events([snap], {"f": 1}, 1, 0)
    counts = retry_accounting([snap], leases, [])
    assert counts["rejected"] == 2 and counts["first_expiry"] == counts["pending_second"] == 1
    assert counts["retry_committed"] == {"stale": 1}
    assert counts["without_confirmed_retry"] == counts["loader_reported"] == 0
    snap["waiting_retries"] = 0
    with pytest.raises(AssertionError):
        retry_accounting([snap], leases, [])
    assert retry_accounting([snap], leases, [dict(exhausted=1)])["loader_reported"] == 1


def test_sync_before_drain_precedes_buffer_publication():
    times = [(1, 3, 0)] * 8
    facts = dict(response=[2] * 8, loss=[2] * 8, stamped=[2] * 8, graded=[True] * 8, reward=[1.0] * 8)
    train1 = dict(events=[("published", 0, 1), ("lease", 1, 1, "a", "f", 1)], active=["a"], ready=[], rows=[])
    drain = dict(
        events=[("commit", 3, 1, "a", "x", 16, times, facts), ("accept", 3, 1, "a", 2)],
        active=[],
        ready=["a"],
        rows=dict(start=2, end=4),
    )
    answer = dict(uid="x", length=2, bins={"1": [1, 0, 0, 0, 0, 1], "0": [1, 0, 0, 0, 0, 1]})
    train2 = dict(
        events=[("published", 5, 2), ("dispose", 6, 2, "a", "consumed", 2)], active=[], ready=[], rows=[answer] * 8
    )
    leases, groups, *_ = audit_events([train1, drain, train2], {"f": 1}, 2, 1)
    assert leases["a"].buffer_at_commit == 1 and leases["a"].commit_version == 2
    r = delays(list(response_records(train2, groups[2], 2)), -1)
    assert r["age_after_commit_sum"] == 0 and r["age_at_commit_sum"] == 8
    assert r["tokens_committed_after_sync_before_publish"] == 16
    assert r["tokens_stamped_with_new_weights_before_publish"] == 8


def test_sampled_correction_caps_and_surrogate_clipping_are_distinct():
    stats = {
        "policy/trained_tokens": 100,
        "policy/correction/truncated_fraction": 0.03,
        "policy/ppo_clip_ratio": 0.0,
    }
    rows = [dict(bins={4: [80, 1, 0], 9: [20, 2, 0]})]
    check_corrections(stats, rows)
    rows[0]["bins"][9] = [20, 0, 2]
    with pytest.raises(AssertionError):
        check_corrections(stats, rows)
