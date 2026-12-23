# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import budget_action


def test_number_and_plan_can_disagree():
    rows = {}
    for trial in budget_action.trials():
        case = trial.case
        if trial.variant.endswith("commit"):
            answer = f"{trial.budget} {case.revised_optimum}"
        else:
            answer = case.revised_optimum
        rows[trial.task.id] = {
            "answer": answer,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 52, "completion_tokens": 4},
            "flags": {},
        }
        if not trial.variant.endswith("hint"):
            assert "applicable final budget is " not in trial.task.messages[0]["content"]
    scores = budget_action.score(rows)
    assert scores["both_number"]["correct"] == 32
    assert scores["both_commit"]["correct"] == scores["both_plan"]["correct"] == 0
    assert scores["recognized"]["correct"] == 0
    assert scores["keep_plan"]["distractor"] == 32
