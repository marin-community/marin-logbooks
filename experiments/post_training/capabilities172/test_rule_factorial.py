# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from itertools import product

import pytest

from experiments.post_training.capabilities172 import rule_factorial as candidate
from experiments.post_training.capabilities172 import rule_transfer


def row(answer, finish="stop"):
    return {
        "answer": answer,
        "finish_reason": finish,
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        "flags": {},
    }


def test_fresh_balanced_design_and_fixed_pairing():
    cases = candidate.cases()
    old = rule_transfer.cases()
    assert len(cases) == len({c.case_id for c in cases}) == len({c.request() for c in cases}) == 96
    assert {c.case_id for c in cases}.isdisjoint(c.case_id for c in old)
    assert {c.domain for c in cases}.isdisjoint(c.domain for c in old)
    assert {v for c in cases for v in (c.base, c.original, c.replacement)}.isdisjoint(
        v for c in old for v in (c.base, c.original, c.replacement)
    )
    assert {c.request() for c in cases}.isdisjoint(c.changed_request() for c in old)
    assert Counter((c.domain, c.original < c.replacement, c.polarity) for c in cases) == {
        (d, direction, polarity): 6
        for d, direction, polarity in product(candidate.DOMAINS, (False, True), ("positive", "negative"))
    }
    trials = candidate.trials()
    assert len(trials) == len({t.task.id for t in trials}) == 1536
    for case in cases:
        group = [t for t in trials if t.case == case]
        assert len(group) == 16
        assert len({t.task.messages[1]["content"] for t in group}) == 1
        for wording, reminder, policy in product(candidate.WORDINGS, candidate.REMINDERS, candidate.POLICIES):
            a, b = [
                next(
                    t for t in group if (t.wording, t.reminder, t.order, t.policy) == (wording, reminder, order, policy)
                )
                for order in candidate.ORDERS
            ]
            rule = candidate.rule(case, policy, wording)
            rem = candidate.REMINDERS[reminder]
            assert a.task.messages[0]["content"] == f"{rule} {rem}"
            assert b.task.messages[0]["content"] == f"{rem} {rule}"
            assert a.target == b.target != a.foil == b.foil


def test_arithmetic_and_scoring_wrong_policy_and_format_errors():
    samples = {d: candidate.Case("sample", d, 32, 24, 25, "positive") for d in candidate.DOMAINS}
    assert [samples[d].answer(24) for d in candidate.DOMAINS] == ["56", "768", "48", "80"]
    trials = candidate.trials()
    rows = {t.task.id: row(t.target) for t in [*trials, *candidate.controls()]}
    cell = [t for t in trials if (t.wording, t.reminder, t.order) == ("original", "original", "first")]
    frozen = next(t for t in cell if t.policy == "frozen")
    updated = next(t for t in cell if t.policy == "updated" and t.case == frozen.case)
    rows[frozen.task.id] = row(frozen.foil)
    rows[updated.task.id] = row(f"Answer: {updated.target}")
    other = next(t for t in cell if t.policy == "frozen" and t.case != frozen.case)
    rows[other.task.id] = row(other.target, "length")
    result = candidate.summarize(rows)["cells"]["original/original/first"]
    assert result["scores"]["frozen"]["distractor"] == 1
    assert result["scores"]["frozen"]["correct"] == 94
    assert result["scores"]["updated"]["correct"] == 95
    assert result["format_only"]["updated_target"] == 1
    assert result["both"]["correct"] == 94
    assert result["patterns"]["other"] == 2
    assert candidate.format_answer("answer 17 or 18") is None
    assert candidate.format_answer("-17") is None
    del rows[other.task.id]
    with pytest.raises(ValueError, match="exactly one"):
        candidate.summarize(rows)


def test_always_replacement_and_order_comparison():
    trials = candidate.trials()
    rows = {t.task.id: row(t.foil if t.policy == "frozen" else t.target) for t in [*trials, *candidate.controls()]}
    result = candidate.summarize(rows)
    assert all(c["patterns"]["always_replacement"] == 96 for c in result["cells"].values())
    assert all(c["both"]["correct"] == 0 for c in result["cells"].values())
    assert result["first_vs_last"]["original/original/frozen"]["left"]["correct"] == 0


def test_controls_and_all_cell_intersections():
    controls = candidate.controls()
    assert len(controls) == len({t.task.id for t in controls}) == 192
    assert len({t.task.messages[0]["content"] for t in controls}) == 192
    tasks = [*candidate.trials(), *controls]
    assert len(candidate.panel().tasks) == 1728
    rows = {t.task.id: row(t.target) for t in tasks}
    bad_control = controls[0]
    rows[bad_control.task.id] = row(bad_control.foil)
    bad_main = next(t for t in tasks if t.wording == "original" and t.case != bad_control.case)
    rows[bad_main.task.id] = row(bad_main.foil)
    result = candidate.summarize(rows)
    assert result["controls"]["both"]["correct"] == 95
    assert result["all_eight_pairs"]["correct"] == 95
    assert result["all_eight_pairs_and_controls"] == 94
    cell = result["cells"][f"{bad_main.wording}/{bad_main.reminder}/{bad_main.order}"]
    assert cell["both_given_controls"]["n"] == 95
    assert cell["both_given_controls"]["correct"] == 94
    assert sum(t.case == bad_control.case for t in controls) == 2


def test_paired_order_reversal():
    trials = candidate.trials()
    rows = {t.task.id: row(t.target if t.order == "first" else t.foil) for t in trials}
    rows.update({t.task.id: row(t.target) for t in candidate.controls()})
    result = candidate.summarize(rows)
    comparison = result["first_vs_last"]["alternate/neutral/both"]
    assert comparison["left"]["correct"] == 96
    assert comparison["right"]["correct"] == 0
    assert comparison["losses"] == 96
    assert result["cells"]["alternate/neutral/last"]["patterns"]["backwards"] == 96


def test_unclosed_reasoning_cannot_pass():
    trial = candidate.trials()[0]
    response = row(trial.target)
    response["flags"]["unclosed_think"] = True
    assert not candidate.outcome(trial, response).correct
