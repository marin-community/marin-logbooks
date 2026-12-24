# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Force concurrent writers to queue behind one slow native rollout transaction."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Semaphore

import pytest
from finestore.rl.rollout_commits import GroupedRolloutLog
from finestore.rl.rollouts import (
    GradeStatus,
    RolloutAttempt,
    RolloutConversation,
    RolloutLog,
    RolloutOutcome,
    RolloutRecord,
    iter_rollouts,
)

TIMEOUT = 15


def record(name: str, reward: float = 1.0) -> RolloutRecord:
    attempt = RolloutAttempt(
        attempt_id="run",
        rollout_id=name,
        phase="train",
        group_id=name[0],
        repetition_index=0,
        retry_index=0,
        finished_at_ms=1000,
        task_id="example",
        native_uid=name,
        harness="local",
        sampling_json="{}",
        stop_reason="stop",
        outcome=RolloutOutcome(status=GradeStatus.GRADED, reward=reward),
    )
    return RolloutRecord(
        attempt, (RolloutConversation(attempt_id="run", rollout_id=name, conversation_index=0, messages=[]),)
    )


class ObservedQueue(deque):
    """Let the test release storage only after the intended writers arrive."""

    def __init__(self):
        super().__init__()
        self.admitted = Semaphore(0)

    def append(self, item):
        super().append(item)
        self.admitted.release()


@pytest.mark.parametrize("fail_second", [False, True])
def test_waiters_share_commit_outcome_and_close_drains_later_writes(tmp_path, monkeypatch, fail_second):
    root = str(tmp_path / "records")
    native = RolloutLog(root)
    log = GroupedRolloutLog(native, max_groups=2)
    observed = ObservedQueue()
    monkeypatch.setattr(log, "_pending", observed)
    write = native.write
    started = [Event(), Event()]
    release = [Event(), Event()]
    batches = []

    def slow_write(records, artifacts):
        index = len(batches)
        batches.append([r.attempt.rollout_id for r in records])
        if index < 2:
            started[index].set()
            assert release[index].wait(TIMEOUT)
        if index == 1 and fail_second:
            raise OSError("commit rejected")
        write(records, artifacts)

    monkeypatch.setattr(native, "write", slow_write)
    with ThreadPoolExecutor(max_workers=5) as pool:
        try:
            futures = []
            for names in ("a", "bB", "c", "d"):
                futures.append(pool.submit(log.write, [record(n) for n in names], {}))
                assert observed.admitted.acquire(timeout=TIMEOUT)
                assert started[0].wait(TIMEOUT)
            release[0].set()
            futures[0].result(timeout=TIMEOUT)
            assert started[1].wait(TIMEOUT)
            closing = pool.submit(log.close)
            assert all(not f.done() for f in (*futures[1:], closing))
            release[1].set()
            for f in futures[1:3]:
                if fail_second:
                    with pytest.raises(OSError, match="commit rejected"):
                        f.result(timeout=TIMEOUT)
                else:
                    f.result(timeout=TIMEOUT)
            futures[3].result(timeout=TIMEOUT)
            closing.result(timeout=TIMEOUT)
        finally:
            for event in release:
                event.set()

    assert batches == [["a"], ["b", "B", "c"], ["d"]]
    expected = "ad" if fail_second else "abBcd"
    assert list(iter_rollouts(root, attempt_id="run")) == [record(n) for n in sorted(expected)]
    with pytest.raises(RuntimeError, match="closed"):
        log.write([record("e")], {})


def test_superseding_groups_and_files_keep_distinct_commits(tmp_path, monkeypatch):
    root = str(tmp_path / "records")
    native = RolloutLog(root)
    log = GroupedRolloutLog(native, max_groups=16)
    observed = ObservedQueue()
    monkeypatch.setattr(log, "_pending", observed)
    write = native.write
    release = Event()
    batches = []

    def slow_write(records, artifacts):
        batches.append(([r.attempt.rollout_id for r in records], artifacts))
        assert release.wait(TIMEOUT)
        write(records, artifacts)

    monkeypatch.setattr(native, "write", slow_write)
    artifact = {"rollout-artifacts/run/c/0": b"content"}
    groups = [(record("a"), {}), (record("b", 0.0), {}), (record("b"), {}), (record("c"), artifact), (record("d"), {})]
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = []
        try:
            for row, files in groups:
                futures.append(pool.submit(log.write, [row], files))
                assert observed.admitted.acquire(timeout=TIMEOUT)
        finally:
            release.set()
        for future in futures:
            future.result(timeout=TIMEOUT)
    log.close()
    assert batches == [(["a"], {}), (["b"], {}), (["b"], {}), (["c"], artifact), (["d"], {})]
    assert list(iter_rollouts(root, attempt_id="run")) == [record(n) for n in "abcd"]
