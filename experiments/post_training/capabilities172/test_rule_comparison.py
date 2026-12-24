# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import rule_comparison, rule_factorial


def answer(value: str, finish: str = "stop") -> dict:
    return {
        "answer": value,
        "flags": {},
        "finish_reason": finish,
        "usage": {"prompt_tokens": 13, "completion_tokens": 2},
    }


def test_shared_failures_stay_together_when_resampling_phrasings():
    trials = rule_factorial.trials()
    controls = rule_factorial.controls()
    before = {t.task.id: answer(t.target) for t in (*trials, *controls)}
    after = before.copy()
    problem = next(t.case for t in trials if t.case.domain == "assembly")
    for t in trials:
        if t.case == problem and t.policy == "updated":
            after[t.task.id] = answer(t.foil)
    other = next(t for t in trials if t.case.domain == "orchard")
    before[other.task.id] = answer(other.target, "length")
    after[controls[0].task.id] = answer(controls[0].foil)
    result = rule_comparison.compare(before, after)
    assert result["mean"]["movements"] == {"8/0": 1, "7/8": 1, "8/8": 94}
    assert result["mean"]["gain"] == pytest.approx(-7 / (8 * 96))
    assert result["without_assembly"]["gain"] == pytest.approx(1 / (8 * 72))
    assert result["every_form"]["wins"] == result["every_form"]["losses"] == 1
    assert result["direct"]["losses"] == 1
    assert sum(form["wins"] for form in result["forms"].values()) == 1
    assert sum(form["losses"] for form in result["forms"].values()) == 8
    del after[other.task.id]
    with pytest.raises(ValueError, match="all decisions"):
        rule_comparison.paired_decisions(after)
