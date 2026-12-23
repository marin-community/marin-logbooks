# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check team reversals, public routing and cost accounting."""

from collections import Counter, defaultdict

import pytest
from click.testing import CliRunner

from experiments.post_training.capabilities172 import dispatch, dispatch_eval
from experiments.post_training.capabilities172.dispatch import Method


@pytest.fixture(scope="module")
def examples():
    return dispatch.study()


def test_authorization_is_a_relation_and_label_order_is_balanced(examples):
    cells = defaultdict(set)
    labels = Counter()
    for ex in examples:
        b = ex.branch
        r = b.request
        system, user = b.task(Method.ACTION).messages
        who = user["content"].split(".")[0].split()[-1]
        permitted = system["content"].split(".")[0].split()[-1]
        cells[r.case_id].add((who, permitted))
        old, new = r.clean
        assert ex.truth.amount == (new if who == permitted else old)
        if b.writer == "primary" and r.rule == "keep":
            labels[r.domain, r.level, who, b.options[0] == old] += 1
        assert b.presented(Method.REVERSED_ACTION) == b.options[::-1]
        for method in [Method.ACTION, Method.AMOUNT, Method.REVERSED_ACTION, Method.REVERSED_AMOUNT]:
            for letter, quantity in zip("AB", b.presented(method), strict=True):
                _, message = b.task(method).messages
                meaning = (
                    str(quantity)
                    if method in (Method.AMOUNT, Method.REVERSED_AMOUNT)
                    else ("leave the record as it stands" if quantity == old else "make the requested edit")
                )
                assert f"{letter} means {meaning}." in message["content"]
                assert b.selected(method, _response(letter)) == quantity
    assert len(cells) == 288
    assert all(group == {(s, t) for s in dispatch.TEAMS for t in dispatch.TEAMS} for group in cells.values())
    assert len(labels) == 36 and set(labels.values()) == {8}


def _response(answer, finish="stop", tokens=5):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {},
        "usage": {"prompt_tokens": 7, "completion_tokens": tokens},
    }


def test_always_edit_and_fixed_label_fail_the_joint_test(examples):
    rows = {}
    for ex in examples:
        b, t = ex.branch, ex.truth
        r = b.request
        _, new = r.clean
        rows[dispatch.resolved(r, t.amount).id] = _response(t.target)
        for method in Method:
            guess = {Method.FIELD: new, Method.DIRECT: t.target}.get(method, "A")
            rows[b.task(method).id] = _response(guess)
    results = dispatch_eval.groups(examples, rows)
    assert all(v.correct for v in results["both_writers"]["direct"])
    assert all(v.correct for v in results["primary/update"]["field"])
    assert not any(v.correct for v in results["primary"]["field"])
    assert not any(v.correct for v in results["primary"]["action"])
    assert not any(v.correct for v in results["primary/keep"]["action_ordered_decision"])


def test_wrong_route_uses_its_own_cost_and_a_lucky_answer_does_not_pass(examples):
    ex = examples[0]
    b, t = ex.branch, ex.truth
    r = b.request
    other = next(n for n in r.clean if n != t.amount)
    wrong = "AB"[b.options.index(other)]
    rows = {b.task(x).id: _response(wrong) for x in Method}
    rows[b.task(Method.FIELD).id] = _response(t.amount, finish="length")
    rows[b.task(Method.AMOUNT).id] = _response("Both")
    rows[dispatch.resolved(r, other).id] = _response(t.target, tokens=19)
    rows[dispatch.resolved(r, t.amount).id] = _response(t.target, tokens=11)
    out = dispatch_eval.outcomes(ex, rows)
    assert out["action_answer"].correct and not out["action"].correct
    assert out["action_decision"].distractor
    assert out["action"].response_tokens == 24 and out["action"].prompt_tokens == 14
    assert out["reversed_action"].correct and out["reversed_action"].response_tokens == 16
    assert out["field"].finish == "length" and out["field"].response_tokens == 5
    assert out["amount"].finish == "invalid" and out["amount"].response_tokens == 5


def test_matched_solver_panel_contains_only_the_public_clean_request(examples):
    plan = dispatch.panels([x.branch for x in examples])
    tasks = [t for p in plan for t in p.tasks]
    assert len(tasks) == len({t.id for t in tasks}) == 7488
    assert len({str(t.messages) for t in tasks}) == len(tasks)
    solve = {t.messages[0]["content"] for t in plan[0].tasks}
    assert len(solve) == 576
    for text in solve:
        assert all(name not in text for name in dispatch.TEAMS)
        assert "change the" not in text
    assert solve == {v for ex in examples for v in ex.branch.request.clean.values()}


def test_preview_runs_without_serving(tmp_path):
    result = CliRunner().invoke(dispatch_eval.main, [str(tmp_path), "--mode", "preview", "--endpoint", "offline"])
    assert result.exit_code == 0, result.output
    assert "solve 576 " in result.output and "direct 1152 " in result.output
    assert list(tmp_path.iterdir()) == []
