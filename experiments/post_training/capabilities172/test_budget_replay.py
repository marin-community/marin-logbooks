# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise frozen assistant replays without consulting target labels to select a plan."""

from experiments.post_training.capabilities172 import budget_replay, packing, single_request


def _answer(value: str, tokens: int, finish: str = "stop") -> dict:
    return {
        "answer": value,
        "finish_reason": finish,
        "usage": {"prompt_tokens": 10, "completion_tokens": tokens},
        "flags": {},
    }


def test_locked_rule_with_wrong_amount_runs_the_other_problem_and_pays_for_it():
    case = packing.cases()[0]
    locked = next(t for t in single_request.trials(case) if t.variant == "keep_plan")
    clean = {f"{case.case_id}/revised": _answer(case.revised_optimum, 23)}
    out = budget_replay.compose(locked, _answer(str(case.revised_budget), 5), clean)
    assert out.distractor and not out.correct
    assert out.prompt_tokens == 20 and out.response_tokens == 28


def test_a_failed_amount_does_not_route_or_disappear():
    case = packing.cases()[0]
    change = next(t for t in single_request.trials(case) if t.variant == "update_plan")
    for reply in [_answer(f"{case.revised_budget} dollars", 5), _answer(str(case.revised_budget), 5, "length")]:
        out = budget_replay.compose(change, reply, {})
        assert not out.correct and out.finish != "stop"
        assert out.prompt_tokens == 10 and out.response_tokens == 5


def test_revised_amount_can_select_a_plan_that_fails_or_runs_out_of_time():
    case = packing.cases()[0]
    trial = next(t for t in single_request.trials(case) if t.variant == "update_plan")
    budget = _answer(str(case.revised_budget), 3)
    key = f"{case.case_id}/revised"
    assert not budget_replay.compose(trial, budget, {key: _answer(case.optimum, 4)}).correct
    assert not budget_replay.compose(trial, budget, {key: _answer(case.revised_optimum, 5, "length")}).correct
    assert budget_replay.compose(trial, budget, {key: _answer(case.revised_optimum, 6)}).correct
