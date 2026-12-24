# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Combine already waiting rollout groups into synchronous FineStore commits."""

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition

from finestore.rl.rollouts import RolloutLog, RolloutRecord


@dataclass(eq=False)
class _Group:
    records: Sequence[RolloutRecord]
    artifacts: Mapping[str, bytes]
    committed: Future[None] = field(default_factory=Future)


class GroupedRolloutLog:
    """Let the oldest waiting writer publish a bounded batch for its peers.

    No timer or background worker is involved. An idle log commits immediately.
    Each caller keeps its rollout lease until the underlying transaction returns.
    """

    def __init__(self, log: RolloutLog, *, max_groups: int):
        if max_groups < 1:
            raise ValueError("A commit must allow at least one rollout group")
        self._log = log
        self._max_groups = max_groups
        self._ready = Condition()
        self._pending: deque[_Group] = deque()
        self._writing = False
        self._closed = False

    def _take_batch(self) -> list[_Group]:
        batch = []
        seen: set[tuple[str, str]] = set()
        while self._pending and len(batch) < self._max_groups:
            candidate = self._pending[0]
            # Keep artifacts isolated and preserve commit order for superseding writes.
            keys = {(r.attempt.attempt_id, r.attempt.rollout_id) for r in candidate.records}
            if batch and (candidate.artifacts or seen.intersection(keys)):
                break
            batch.append(self._pending.popleft())
            if candidate.artifacts:
                break
            seen.update(keys)
        return batch

    def write(self, records: Sequence[RolloutRecord], artifacts: Mapping[str, bytes]) -> None:
        """Return after the native commit, propagating a failure to each caller in it."""
        group = _Group(records, artifacts)
        with self._ready:
            if self._closed:
                raise RuntimeError("Rollout archive closed")
            if not records:
                return
            self._pending.append(group)
            self._ready.wait_for(lambda: group.committed.done() or (not self._writing and self._pending[0] is group))
            if group.committed.done():
                group.committed.result()
                return
            batch = self._take_batch()
            self._writing = True

        try:
            self._log.write([record for item in batch for record in item.records], batch[0].artifacts)
        except BaseException as error:
            for item in batch:
                item.committed.set_exception(error)
            raise
        else:
            for item in batch:
                item.committed.set_result(None)
        finally:
            with self._ready:
                self._writing = False
                self._ready.notify_all()

    def close(self) -> None:
        """Drain admitted writes, including threads left running by cancelled tasks."""
        with self._ready:
            self._closed = True
            self._ready.wait_for(lambda: not self._writing and not self._pending)
            self._log.close()
