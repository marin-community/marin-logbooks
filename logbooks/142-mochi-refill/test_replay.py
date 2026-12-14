# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .replay import simulate


@pytest.mark.parametrize("rule", ["completion", "group", "prefetch", "full"])
def test_machine_capacity_includes_queued_rollouts(rule):
    def run(slots):
        return simulate(
            {"calibforge": [[(1, 1, 0)] * 8]},
            scale=1,
            mix={"calibforge": 1},
            rule=rule,
            age=8,
            train=0.125,
            seed=0,
            updates=12,
            factor=2,
            machine_slots=slots,
        )

    limited = run(4)
    assert limited["first_wait"] == 2
    assert limited["history"][-1][0] == 24.125
    assert limited["assigned_queue_seconds"] > 0 and limited["tokens"] == 96
    for slots in (None, 32):
        relaxed = run(slots)
        assert relaxed["first_wait"] == 1 and relaxed["assigned_queue_seconds"] == 0
        assert relaxed["tokens"] == 96


def test_drain_keeps_already_dispatched_work_and_resumes_with_ready_groups():
    run = simulate(
        {"calibforge": [[(1, 1, 0)] * 8]},
        scale=1,
        mix={"calibforge": 1},
        rule="completion",
        age=8,
        train=0.125,
        seed=0,
        updates=2,
        factor=2,
        machine_slots=4,
        drain_at=(1, 2),
    )
    assert run["drains"] == {i: dict(active=32, groups=4, seconds=7.875) for i in (1, 2)}
    assert run["history"] == [(2.125, 2.0, 8, 0), (10.125, 2.0, 16, 0)]
    assert run["elapsed_with_drains"] == 18
    assert run["pending"] == 7 and run["active"] == 0


def test_machine_worker_owns_the_whole_group():
    def run(workers):
        return simulate(
            {"calibforge": [[(1, 1, 0)] * 8]},
            scale=1,
            mix={"calibforge": 1},
            rule="completion",
            age=8,
            train=0.125,
            seed=0,
            updates=2,
            factor=2,
            machine_slots=8,
            workers=workers,
            drain_at=(2,),
        )

    shared = run(1)
    split = run(2)
    assert shared["first_wait"] == 1
    assert split["first_wait"] == 2
    assert split["history"][1][0] == 2.25  # The other worker also had a complete group at t=2.
    assert shared["tokens"] == split["tokens"] == 16
    assert split["active"] == 0
    with pytest.raises(AssertionError):
        run(3)
