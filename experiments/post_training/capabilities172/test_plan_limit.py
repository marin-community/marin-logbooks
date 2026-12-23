# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that time and display changes preserve both planning problems."""

from experiments.post_training.capabilities172 import packing, plan_limit


def test_budget_extension_preserves_problems_and_ordered_display_preserves_values():
    sample = packing.generate(8035, 2, "duration-")
    groups = plan_limit.variants(sample)
    original, extended, ordered = plan_limit.panels(groups)
    assert [t.messages for t in original.tasks] == [t.messages for t in extended.tasks]
    assert len({t.id for p in (original, extended, ordered) for t in p.tasks}) == 36
    assert [t.messages for t in original.tasks] != [t.messages for t in ordered.tasks]
    for t, u in zip(groups["original"], groups["ordered"], strict=True):
        assert sorted(t.case.activities, key=lambda a: a.label) == list(u.case.activities)
        assert (t.target, t.budget, t.foil) == (u.target, u.budget, u.foil)


def test_incomplete_answers_and_order_errors_have_different_costs():
    cases = packing.generate(8035, 2, "duration-")[:2]
    trials = plan_limit.presentations(cases, "original")
    rows = {
        t.task.id: {
            "answer": t.target,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 73, "completion_tokens": 650},
            "flags": {},
        }
        for t in trials
    }
    rows[trials[0].task.id]["answer"] = trials[0].target[::-1]
    rows[trials[-1].task.id]["finish_reason"] = "length"
    rows[trials[-1].task.id]["usage"]["completion_tokens"] = 4096
    outcomes, counts = plan_limit.scores(trials, rows)
    assert counts == {"format": 1, "correct": 2, "unfinished": 1}
    assert [t.correct for t in outcomes["both"]] == [False, False]
    assert [t.correct for t in outcomes["both_sets"]] == [True, False]
    assert [t.response_tokens for t in outcomes["both"]] == [1300, 4746]
