# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import bill_eval as bills
from experiments.post_training.capabilities172 import itemized_repair as repair


def _reply(text: str, reason: str = "stop") -> dict:
    return {
        "finish_reason": reason,
        "answer": text,
        "usage": {"completion_tokens": 19, "prompt_tokens": 70},
        "flags": {"unclosed_think": False},
    }


def test_replay_uses_only_the_selected_branch_and_costs_both_sides():
    first = repair.drafts("dev")[:6]
    good = {d.case: d.answer for d in first if d.view == repair.View.GOOD}
    math = {d.case: d.answer for d in first if d.view == repair.View.MATH}
    # Reopening an accurate estimate spoils it. Only the matching cue fixes the two wrong drafts.
    rows = {}
    choices = {}
    for d in first:
        for cue in repair.Cue:
            answer = good[d.case] if cue.value == d.view.value else math[d.case]
            rows[repair.followup(d, cue).id] = _reply(answer)
        action = "accept" if d.view == repair.View.GOOD else d.view.value
        choices[d.case, d.view] = bills.Request(action, 29, 8)

    selected = dict(choices)
    selected[first[0].case, repair.View.MATH] = bills.Request("accept", 29, 8)
    selected[first[3].case, repair.View.RATE] = bills.Request("invalid", 29, 8)
    results = bills.summarize(first, rows, {"customer": choices, "mistakes": selected})
    assert results["all"]["customer"]["correct"] == 2
    assert results["all"]["mistakes"]["correct"] == 0
    assert results["all"]["customer"]["response_tokens"] == 6 * 8 + 4 * 19
    assert results["all"]["customer"]["prompt_tokens"] == 6 * 29 + 4 * 70
    assert results["details"]["customer"]["repaired"] == 4
    assert results["details"]["mistakes"]["wrong_accepted"] == 1
    assert results["details"]["mistakes"]["invalid"] == 1
    assert results["details"]["mistakes"]["assistant_tokens"] == 2 * 19
    assert results["details"]["retry"]["lost_good"] == 2
    assert results["paired"]["retry_to_customer/all"]["wins"] == 2

    rows.popitem()
    with pytest.raises(ValueError, match="single response"):
        bills.summarize(first, rows, {"customer": choices})


def test_success_requires_complete_strict_reply():
    good, rate, _ = repair.drafts("dev")[:3]
    truncated = bills.continuation(rate, _reply(good.answer, "length"))
    assert not truncated.strict.correct
    assert not truncated.fields
    loose = bills.continuation(rate, _reply(good.answer.replace("$", "")))
    assert not loose.strict.correct
    assert loose.fields
    assert bills.continuation(rate, _reply(good.answer)).strict.correct
