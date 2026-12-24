# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the worker's policy step, the optimizer update and storage file identity separate."""

import pytest

from experiments.post_training.capabilities172.archive_clock import Delivery, Group, Shard, comparison, matched_groups


def _copies(uid: str, policy: int, lease: str, finish: int) -> list[dict]:
    return [
        {
            "native_uid": uid,
            "policy_step": policy,
            "group_id": lease,
            "repetition_index": rep,
            "retry_index": 0,
            "finished_at_ms": finish - rep * 5,
        }
        for rep in range(4)
    ]


def test_prefetch_reuses_uid_and_finishes_out_of_order():
    events = {("7", 3): Delivery(5, 90.5, 4.2)}
    rows = _copies("7", 5, "other", 81000) + _copies("7", 3, "consumed", 80100)
    (group,) = matched_groups(events, rows)
    assert group.group_id == "consumed"
    assert group.finished == 80.1
    assert group.delivery.batch == 5


def test_four_replies_can_mix_two_leases_or_hide_a_retry():
    events = {("7", 3): Delivery(5, 90.5, 4.2)}
    rows = _copies("7", 3, "first", 81000)
    for change in ({"group_id": "second"}, {"retry_index": 1}, {"repetition_index": 1}):
        with pytest.raises(ValueError, match="ambiguous"):
            matched_groups(events, [rows[0] | change, *rows[1:]])


def test_compaction_or_duplicate_physical_records_cannot_substitute_for_a_missing_file():
    groups = matched_groups({("1", 1): Delivery(1, 90, 1)}, _copies("1", 1, "lease", 80000))
    with pytest.raises(ValueError, match="original shard"):
        comparison(groups, [])


def test_last_writer_can_have_the_first_answer():
    # The slowest write belongs to the earlier of two groups. Other updates include an evaluation stall.
    groups = [Group("early", 1, Delivery(1, 10.04, 0.3)), Group("late", 4, Delivery(1, 10.02, 4))]
    groups += [Group(str(i), 10, Delivery(i, 100 if i in {13, 25} else 11, 0.1)) for i in range(2, 26)]
    stats = comparison(groups, [Shard("late", "w", 5), Shard("early", "w", 9)])
    assert stats["first_finish_to_storage"] == 5
    assert stats["first_storage_to_event"] == pytest.approx(1.02)
    assert stats["first_median_group_finish_to_storage"] == 4.5
    assert stats["ordinary_finish_to_event_range"] == [1, 1]
