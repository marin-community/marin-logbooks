# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from .replay import MIXED
from .tool_replay import durations, project


def test_use_inner_clock_once_and_fall_back_if_unavailable():
    def record(i, retry, seconds):
        return dict(
            group_id="group",
            repetition_index=i,
            retry_index=retry,
            metrics=[dict(name="timing/attempt", value=seconds)],
        )

    tool = SimpleNamespace(
        family="calibforge", commit=11, timing=[(0, 10, int(i == 0)) for i in range(8)], facts=dict(loss=[7] * 8)
    )
    groups = {"group": tool, "active": SimpleNamespace(family="calibforge", commit=None)}
    attempts = [record(i, 0, 4) for i in range(6)] + [record(0, 1, 2), record(6, 0, 12)]
    bank, stats = durations(groups, attempts)
    assert [r[1] for r in bank["calibforge"][0]] == [6, 4, 4, 4, 4, 4, 10, 10]
    assert stats["tool_elapsed_s"] == 80 and stats["tool_service_s"] == 46
    assert stats["clock_conflicts"] == stats["missing_inner_clock"] == stats["unfinished_calibforge"] == 1
    with pytest.raises(AssertionError):
        durations(groups, attempts + attempts[:1])


def test_same_duration_model_respects_replay_clock_and_cost():
    bank = {family: [[(1, 1, 0)] * 8] for family in MIXED}
    report = project(bank, age=16, updates=24, scale=4, slots=224, workers=32, train=1, seeds=2)
    assert len(report["cases"]) == 2
    for row in report["cases"]:
        assert row["through_four_s"] <= row["through_midpoint_s"] <= row["total_s"]
        assert row["training_s"] + row["first_drain_s"] + row["final_drain_s"] == row["total_s"]
        assert row["gb200h_excluding_other_costs"] == pytest.approx(row["total_s"] * 640 / 3600)
