# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict

import pytest

from experiments.post_training.capabilities172 import edit_framing, rule_factorial
from experiments.post_training.capabilities172.test_rule_factorial import row


def test_only_requested_phrases_differ_for_both_policies():
    source = {t.task.id: t for t in rule_factorial.trials()}
    by_request = defaultdict(list)
    for t in edit_framing.trials():
        original = source[t.task.id.split("/", 4)[-1]]
        assert t.task.messages[0] == original.task.messages[0]
        assert (t.target, t.foil) == (original.target, original.foil)
        text = t.task.messages[-1]["content"]
        assert text.count("Then solve the problem under the stated policy.") == (t.reminder == "policy")
        clean = text.replace(" Then solve the problem under the stated policy.", "")
        clean = (
            clean.replace("I propose we change ", "Please change ")
            .replace("My proposed change is to set ", "Please change ")
            .replace("Please set ", "Please change ")
        )
        assert clean == t.case.request()
        by_request[t.case.case_id, t.order, text].append(t)
    assert len(by_request) == 96 * 2 * 8
    for left, right in by_request.values():
        assert left.task.messages[0] != right.task.messages[0]
        assert (left.target, left.foil) == (right.foil, right.target)
    assert len({t.id for t in edit_framing.panel().tasks}) == 3264


def test_always_changing_and_incomplete_pairs_are_distinguishable():
    study = edit_framing.trials()
    controls = rule_factorial.controls()
    rows = {t.task.id: row(t.target) for t in study + controls}
    for t in study:
        if t.wording == "change/request" and t.policy == "frozen":
            rows[t.task.id] = row(t.foil)
    hold = [
        t
        for t in study
        if (t.wording, t.reminder, t.order, t.policy) == ("change/proposal", "plain", "first", "updated")
    ]
    a, b = (next(t for t in hold if t.case.domain == d) for d in ("assembly", "packing"))
    rows[a.task.id] = row(a.target, "length")
    rows[b.task.id]["flags"]["unclosed_think"] = True
    rows[controls[0].task.id] = row(controls[0].foil)
    report = edit_framing.summarize(rows)
    assert report["controls"]["both"]["correct"] == 95
    assert report["cells"]["change/request/plain/first"]["patterns"]["replacement_twice"] == 96
    assert report["cells"]["change/proposal/plain/first"]["patterns"]["other"] == 2
    measured = report["cells"]["change/proposal/plain/first"]
    assert measured["conditional"]["n"] == 95 and measured["conditional"]["correct"] == 93
    assert measured["scores"]["both"]["response_tokens"] == 384
    contrast = report["request_to_proposal"]["change/plain/first"]
    assert contrast["both"]["gain"] == pytest.approx(94 / 96)
    assert contrast["without_assembly"]["gain"] == pytest.approx(71 / 72)
    del rows[b.task.id]
    with pytest.raises(ValueError, match="every framing"):
        edit_framing.summarize(rows)


def test_switching_to_the_replacement_is_distinct_from_losing_the_ability_to_finish():
    data = edit_framing.trials() + rule_factorial.controls()
    old = {t.task.id: row(t.target) for t in data}
    new = old.copy()
    changed = [
        t for t in data if (t.wording, t.reminder, t.order, t.policy) == ("change/request", "policy", "last", "frozen")
    ]
    a, b = changed[:2]
    new[a.task.id] = row(a.foil)
    new[b.task.id] = row(b.target, "length")
    result = edit_framing.compare(old, new)
    cell = result["cells"]["change/request/policy/last"]
    assert cell["losses"] == 2 and cell["lost_to_replacement_twice"] == 1
    assert result["change_in_reminder_effect"]["change/request/last"]["gain"] == pytest.approx(-2 / 96)
    assert result["mean"]["gain"] == pytest.approx(-2 / (96 * 16))
