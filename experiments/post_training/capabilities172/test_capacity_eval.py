# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import capacity_eval as study


def test_prompt_reversals_and_shared_calculation_controls():
    identifiers = [case.identifier for case in study.history.cases("dev")]
    rows = {}
    for trial in study.trials("dev"):
        item = trial.case.tasks[trial.branch]
        answer = str(item.answer)
        flags = {"unclosed_think": False}
        finish = "stop"
        i = trial.case.identifier
        if i == identifiers[0] and trial.label == "generic/keep_a":
            answer = str(item.foils["opposite"])
        if i == identifiers[1] and trial.label == "decision/change_b":
            flags["unclosed_think"] = True
        if i == identifiers[2] and trial.label == "generic/keep_b":
            answer = str(item.foils["opening"])
        if i == identifiers[3] and trial.label == "generic/change_a":
            answer += " trucks"
        if i == identifiers[4] and trial.label == "direct/calc_keep":
            finish = "length"
        if i == identifiers[5] and trial.label == "generic/keep_a":
            answer = f" {answer}\n"
        rows[trial.task.id] = dict(
            answer=answer, flags=flags, finish_reason=finish, usage={"prompt_tokens": 42, "completion_tokens": 6}
        )
    plan = study.panel("dev")
    assert len(plan.tasks) == len(rows) == len(identifiers) * 18
    assert {t.id for t in plan.tasks} == rows.keys()
    result = study.summarize("dev", rows)
    comparison = result["changes"]["generic_to_decision/all"]
    assert (comparison["wins"], comparison["losses"]) == (3, 1)
    assert result["details"]["generic/keep_a"]["opposite"] == 1
    assert result["details"]["generic/keep_b"]["opening"] == 1
    assert result["details"]["generic/change_a"]["other"] == 1
    assert result["scores"]["decision/with_calculations"]["correct"] == len(identifiers) - 2
    assert result["scores"]["generic/keep"]["correct"] == len(identifiers) - 2
    assert result["scores"]["generic/all"]["response_tokens"] == 4 * 6 * len(identifiers)
    rows.pop(next(iter(rows)))
    with pytest.raises(ValueError, match="missing planning"):
        study.measures("dev", rows)


def test_one_call_reminders_do_not_change_any_earlier_records():
    first = study.history.cases("dev")[0]
    for key in study.BRANCHES:
        original = first.tasks[key].messages
        direct = study.Trial(first, key, "direct").task.messages
        decision = study.Trial(first, key, "decision").task.messages
        assert direct == original
        assert decision[:-1] == original[:-1]
        assert decision[-1] == {
            "role": "user",
            "content": direct[-1]["content"] + " " + study.one_call.PROMPTS["primary"],
        }
