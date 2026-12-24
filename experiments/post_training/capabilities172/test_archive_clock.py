# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the worker's policy step, the optimizer update and storage file identity separate."""

import pytest

from experiments.post_training.capabilities172.archive_clock import (
    Delivery,
    Group,
    Shard,
    comparison,
    matched_groups,
    matched_shard_rows,
)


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
    stats = comparison(groups, [Shard("late", "w", 5, "f1"), Shard("early", "w", 9, "f2")])
    assert stats["first_finish_to_storage"] == 5
    assert stats["first_storage_to_event"] == pytest.approx(1.02)
    assert stats["first_median_group_finish_to_storage"] == 4.5
    assert stats["ordinary_finish_to_event_range"] == [1, 1]


def test_batched_original_files_match_groups_and_report_physical_counts():
    events = {(str(i), 1): Delivery(1, 10, 1) for i in range(4)}
    logical = [_copies(str(i), 1, f"lease{i}", 1000 + i * 1000) for i in range(4)]
    groups = matched_groups(events, [row for copies in logical for row in copies])
    wanted = {group.group_id: group for group in groups}

    def physical(copies, attempt="run", phase="train"):
        return [row | {"attempt_id": attempt, "phase": phase} for row in copies]

    batched = physical(logical[0]) + physical(logical[1])
    batched += physical(_copies("extra", 1, "prefetch", 5000))
    batched += physical(logical[0], phase="eval") + physical(logical[1], attempt="other")
    shards = matched_shard_rows("root/w=a/g=0/batch", 6, batched, "run", wanted)
    shards += matched_shard_rows("root/w=a/g=0/single", 7, physical(logical[2]), "run", wanted)
    shards += matched_shard_rows("root/w=b/g=0/single", 8, physical(logical[3]), "run", wanted)
    stats = comparison(groups, shards, updates=2)
    assert stats["first_files"] == 3
    assert stats["first_max_groups_per_file"] == 2
    assert [(w["groups"], w["files"]) for w in stats["first_writers"]] == [(1, 1), (3, 2)]
    assert stats["ordinary_finish_to_event_median"] is None
    assert stats["ordinary_finish_to_event_range"] is None

    with pytest.raises(ValueError, match="original shard"):
        comparison(groups, shards + shards[:1], updates=2)
    with pytest.raises(ValueError, match="original shard"):
        comparison(groups, shards[:-1], updates=2)
    broken = batched.copy()
    broken[1] = broken[1] | {"finished_at_ms": broken[1]["finished_at_ms"] - 1}
    with pytest.raises(ValueError, match="Physical and logical"):
        matched_shard_rows("root/w=a/g=0/batch", 6, broken, "run", wanted)
    broken = batched.copy()
    broken[1] = broken[1] | {"repetition_index": 0}
    with pytest.raises(ValueError, match="Physical and logical"):
        matched_shard_rows("root/w=a/g=0/batch", 6, broken, "run", wanted)
