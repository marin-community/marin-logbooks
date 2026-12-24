# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import audit, paired_schedule, practice_pairs, progress
from experiments.post_training.capabilities172.test_advantage_lengths import group
from experiments.post_training.capabilities172.test_practice_pairs import example


def test_success_frequency_and_exploration_can_move_in_opposite_directions():
    before = [example("a", "freeze", 1, 0, 0, False), example("b", "freeze", 1, 0, 4, False)]
    after = [replace(row, stopped_correct=1, mixed=True) for row in before]
    summary = paired_schedule.matched_frozen(before, after)
    assert summary["gain"] == -0.25
    assert summary["any_pass"]["gain"] == 0.5
    assert summary["any_pass"]["wins"] == 1
    assert summary["right"]["mixed"] == 2
    with pytest.raises(ValueError, match="identical frozen"):
        paired_schedule.matched_frozen(before, [replace(after[0], batch=2), after[1]])
    with pytest.raises(ValueError, match="identical frozen"):
        paired_schedule.matched_frozen(before, [after[0], replace(after[1], task=replace(after[1].task, answer="7"))])


def test_an_interrupted_prefix_cannot_pass_the_full_audit(monkeypatch):
    monkeypatch.setattr(practice_pairs, "GROUPS_PER_STEP", 1)
    tasks = {k: audit.Expected(k, "edit", "answer") for k in ("task-a-freeze", "task-b-freeze")}
    rows = [dict(row, prompt_matched=True) for row in group(1, "a-freeze", [(1, "stop", 2)] * 4)]
    recovered = practice_pairs.prefix_observations(tasks, rows, 1)
    assert recovered[0].stopped_correct == 4
    with pytest.raises(ValueError, match="expected prefix"):
        practice_pairs.observations(tasks, rows)
    with pytest.raises(ValueError, match="Incomplete native validation"):
        progress.validation_panels([], False, (0, 12))
