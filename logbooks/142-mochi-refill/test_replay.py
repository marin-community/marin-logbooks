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
