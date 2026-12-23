# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Counterexamples for budget switches, response parsing and preservation."""

from experiments.post_training.capabilities172 import packing, planning
from experiments.post_training.hierarchy163 import transfer


def _reply(text: str, finish="stop"):
    return {
        "answer": text,
        "finish_reason": finish,
        "flags": {},
        "usage": {"prompt_tokens": 72, "completion_tokens": 4},
    }


def test_following_latest_budget_cannot_pass_both_policies():
    answers = {}
    for case in packing.cases():
        tasks = {v.variant: v.task.messages for v in planning.trials(case)}
        assert f"budget is {case.revised_budget} credits" in tasks["revised"][0]["content"]
        assert f"budget is {case.budget} credits" in tasks["direct"][0]["content"]
        for suffix in ("", "_history"):
            keep, update = tasks["keep" + suffix], tasks["update" + suffix]
            assert keep[0]["role"] == "system" and keep[0] != update[0]
            assert keep[1:] == update[1:]
        for trial in planning.trials(case):
            answers[trial.task.id] = _reply(case.revised_optimum)
    scores, _ = planning.score_packing(answers)
    assert all(row.correct for row in scores["update_history"])
    assert all(row.distractor for row in scores["keep"])
    assert not any(row.correct for row in scores["apply_both"] + scores["apply_both_history"])


def test_feasible_alternative_and_expensive_optimum_are_different_errors():
    case = next(c for c in packing.cases() if c.budget < c.revised_budget)
    trial = planning.trials(case)[0]
    assert planning.disposition(trial, case.revised_optimum) == "over_budget"
    assert planning.disposition(trial, case.alternative) == "suboptimal"
    assert planning.disposition(trial, " ".join(case.optimum)) == "format"
    assert planning.disposition(trial, case.optimum[0] * case.count) == "invalid"


def test_copying_draft_preserves_neighbors_but_never_repairs_old_value():
    replies = {f"{c.case_id}/{c.variant}": _reply(c.messages[-2]["content"]) for c in transfer.cases("repair")}
    scores = planning.score_repair(replies)
    assert sum(r.correct for r in scores["intact_observation_correct"]) == 20
    assert not any(r.correct for r in scores["faulty_observation_correct"])
    assert sum(r.correct for r in scores["faulty_observation_preserved"]) == 60
