# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks on answer order, policy pairs and strict completion limits."""

from experiments.post_training.capabilities172 import constraints, packing, planning


def test_reversing_candidates_separates_policy_use_from_position():
    replies = {}
    for case in packing.cases():
        trials = {p.variant: p for p in constraints.probes(case)}
        for suffix in ("budget", "old_first", "new_first"):
            a, b = trials[f"keep_{suffix}"], trials[f"update_{suffix}"]
            assert a.target == b.foil and a.foil == b.target
            assert a.task.messages[1] == b.task.messages[1]
            assert a.task.messages[0] != b.task.messages[0]
            for probe in (a, b):
                text = probe.task.messages[-1]["content"]
                if suffix == "budget":
                    assert "whole number" in text and planning.OUTPUT not in text
                    answer = probe.target
                else:
                    first = case.optimum if suffix == "old_first" else case.revised_optimum
                    assert text.split("these two plans: ")[1].split()[0] == first
                    answer = first
                replies[probe.task.id] = {
                    "answer": answer,
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2},
                    "flags": {},
                }
    outcomes = constraints.grade_switches(replies)
    assert all(r.correct for r in outcomes["both_budget"])
    assert not any(r.correct for r in outcomes["all_choices"])


def test_long_solve_only_changes_the_reply_limit_and_request_limit():
    _, short, long = constraints.panels()
    original = {item.id: item.messages for item in planning.plan_panels()[0].tasks}
    assert len(short.tasks) == 192 and short.tasks == long.tasks
    for task in short.tasks:
        assert original[task.id] == task.messages
    assert short.budget.max_completion_tokens < long.budget.max_completion_tokens
