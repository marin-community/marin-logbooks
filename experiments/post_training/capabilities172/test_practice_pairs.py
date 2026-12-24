# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check timing, reward and answer distinctions on the two actual schedules."""

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import audit, practice_pairs
from experiments.post_training.capabilities172.practice_pairs import Practice
from experiments.post_training.capabilities172.test_advantage_lengths import group


def example(case, role, batch, step, correct, mixed):
    task = audit.Expected(
        f"{case}-{role}", "example", "6" if role == "freeze" else "5", (("system", role), ("user", "Set it to 5."))
    )
    return Practice(task, batch, step, correct, mixed, 0)


def test_optimizer_order_can_differ_from_rollout_order():
    events = [
        example("a", "update", 5, 3, 4, False),
        example("a", "freeze", 5, 4, 2, True),
        example("b", "update", 2, 0, 1, True),
        example("b", "freeze", 15, 13, 1, True),
    ]
    summary = practice_pairs.summarize(events)
    assert summary["batch_gaps"] == {0: 1, -13: 1}
    assert summary["policy_gaps"] == {-1: 1, -13: 1}
    assert summary["pairs"]["mixed_both"] == 1
    assert summary["pairs"]["sampled_both"] == 2
    assert summary["pairs"]["correct_crosses"] == 9
    assert summary["blocks"]["5/update"]["correct"] == 5
    assert summary["blocks"]["15/freeze"]["correct"] == 1


def test_a_pass_at_the_token_limit_can_supply_reward_without_a_valid_stop():
    frozen = replace(example("a", "freeze", 1, 0, 0, True), truncated=1)
    updated = example("a", "update", 13, 11, 2, True)
    summary = practice_pairs.summarize([frozen, updated])
    assert summary["by_gap"][12]["sampled_both"] == 0
    assert summary["by_gap"][12]["mixed_both"] == 1
    unpaired = practice_pairs.summarize([frozen, example("b", "update", 1, 0, 4, False)])
    assert unpaired["inputs"] == 2 and not unpaired["pairs"]


def test_opposing_labels_alone_do_not_identify_a_pair():
    frozen = example("a", "freeze", 1, 0, 1, True)
    updated = example("a", "update", 13, 11, 4, False)
    task = replace(updated.task, prompt=(("system", "update"), ("user", "Please apply the change.")))
    with pytest.raises(ValueError, match="identical user"):
        practice_pairs.summarize([frozen, replace(updated, task=task)])


def test_reassigning_intact_groups_to_wrong_updates_is_detected(monkeypatch):
    monkeypatch.setattr(practice_pairs, "STEPS", 2)
    monkeypatch.setattr(practice_pairs, "GROUPS_PER_STEP", 1)
    tasks = {}
    rows = []
    for batch, role in enumerate(("freeze", "update"), start=1):
        key = "task-a-" + role
        tasks[key] = audit.Expected(key, "edit", "answer", (("system", role), ("user", "Apply the change.")))
        raw = group(batch, "a-" + role, [(1, "stop", 4), (1, "length", 6), (0, "stop", 9), (0, "length", 10)])
        rows.extend(dict(r, prompt_matched=True) for r in raw)
    observations = practice_pairs.observations(tasks, rows[::-1])
    assert [(v.batch, v.stopped_correct, v.truncated, v.mixed) for v in observations] == [
        (1, 1, 2, True),
        (2, 1, 2, True),
    ]
    with pytest.raises(ValueError, match="Wrong update"):
        practice_pairs.observations(tasks, [dict(r, batch=3 - r["batch"]) for r in rows])
