# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .wall_budget import budget, wall_splits


def sample(n):
    steps = [dict(total=10, compile=0, evaluation=0, drain=0, checkpoint=0) for _ in range(n)]
    steps[0].update(total=12, compile=2)
    for i in range(11, n, 12):
        steps[i].update(total=27, evaluation=15, drain=12, checkpoint=2)
    job = dict(to_first_dispatch_s=23, startup_to_sync_s=20)
    if n == 24:
        job["teardown_s"] = 5
    observed = dict(
        attempt="abc",
        steps=steps,
        job=job,
        clock=dict(first_publish=1000, training_end=1000 + sum(r["total"] for r in steps) + n / 10),
    )
    small = dict(
        workers=32,
        racks=3,
        machine_slots=224,
        median_s=dict(through_four_s=40, through_midpoint_s=120, training_s=240),
        cases=[dict(first_drain_s=6, final_drain_s=6)],
    )
    large = dict(
        workers=32, racks=10, machine_slots=224, cases=[dict(seed=1, training_s=400, first_drain_s=30, final_drain_s=20)]
    )
    return observed, dict(attempt="abc", commit="x", observed_through=n, forecast_updates=24, estimates=[small, large])


def test_charge_each_interval_once():
    observed, replay = sample(24)
    split = wall_splits(observed)
    assert split["training_s"] == 240 and split["drain_s"] == 24 and split["eval_after_drain_s"] == 6
    assert sum(v for k, v in split.items() if k.endswith("_s") and k != "measured_wall_s") == pytest.approx(
        split["measured_wall_s"]
    )
    result = budget(observed, replay, gpu_s=550, coordinator_s=600, queue_s=80, startup_extra_s=5, cold_s=4)
    assert result["limits"]["effective_s"] == 520
    assert result["raw"]["median_s"] == pytest.approx(450 + 28 + 6 + 4 + 2.4 + 5 + 4)
    assert result["scaled"]["median_s"] == pytest.approx(result["raw"]["median_s"] + 50)
    assert result["raw"]["over_limit"] == 0 and result["slower_only"]["over_limit"] == 1
    assert not result["incomplete"] and result["unmeasured"] == []


@pytest.mark.parametrize("through", (4, 12))
def test_no_assumed_checkpoint_or_teardown(through):
    observed, replay = sample(through)
    report = budget(observed, replay, gpu_s=300, coordinator_s=650, queue_s=80, startup_extra_s=0, cold_s=4)
    assert report["incomplete"] and report["limits"]["effective_s"] == 300
    assert report["unmeasured"] == (["checkpoint_s", "teardown_s"] if through == 4 else ["teardown_s"])
    assert report["small_model"]["train_ratio"] == 1
    assert report["slower_only"]["over_limit"] == 1
    assert report["projected_overhead"]["eval_after_drain_s"] == 6
