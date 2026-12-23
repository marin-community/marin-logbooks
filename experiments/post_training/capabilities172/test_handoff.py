# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the decision handoff and its paired scoring."""

from dataclasses import replace

from experiments.post_training.capabilities172 import dispatch, handoff


def response(answer, finish="stop", tokens=5):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {},
        "usage": {"prompt_tokens": 7, "completion_tokens": tokens},
    }


def example_pair():
    primary = [ex for ex in dispatch.study() if ex.branch.writer == "primary"]
    case = primary[0].branch.request.case_id
    return [ex for ex in primary if ex.branch.request.case_id == case]


def test_handoff_preserves_original_question_and_renders_only_selected_action_or_quantity():
    for ex in example_pair():
        b = ex.branch
        r = b.request
        original = b.task(dispatch.Method.DIRECT).messages
        control = handoff.task(b, "control").messages
        assert control == original
        for amount, operation in zip(r.clean, dispatch.OPERATIONS, strict=True):
            action = handoff.task(b, "action_handoff", amount).messages
            quantity = handoff.task(b, "quantity_handoff", amount).messages
            assert action[0] == quantity[0] == original[0]
            assert action[1]["content"] == original[1]["content"] + f"\nThe selected action is to {operation}."
            assert quantity[1]["content"] == original[1]["content"] + f"\nThe selected final {r.field} is {amount}."


def test_handoff_wrong_and_invalid_decisions_are_failures_and_keep_costs():
    examples = example_pair()
    dispatch_rows, rows = {}, {}
    for ex in examples:
        b, truth = ex.branch, ex.truth
        r = b.request
        wrong = next(n for n in r.clean if n != truth.amount)
        for method in dispatch.Method:
            dispatch_rows[b.task(method).id] = response("AB"[b.options.index(wrong)])
        dispatch_rows[b.task(dispatch.Method.DIRECT).id] = response(truth.target, tokens=13)
        for amount in r.clean:
            dispatch_rows[dispatch.resolved(r, amount).id] = response(truth.target, tokens=11)
        rows[handoff.task(b, "control").id] = response(truth.target, tokens=17)
        for label in handoff.HANDOFFS:
            rows[handoff.task(b, label, wrong).id] = response(truth.target, tokens=19)
    invalid = examples[1]
    dispatch_rows[invalid.branch.task(dispatch.Method.ACTION).id] = response("both", tokens=3)
    plan = handoff.panels(examples, dispatch_rows)
    assert [len(panel.tasks) for panel in plan] == [2, 1, 1]
    first = handoff.outcomes(examples[0], dispatch_rows, rows)
    assert first["control"].correct and first["direct"].correct
    assert not first["action_clean"].correct
    assert all(not first[label].correct and first[label].response_tokens == 24 for label in handoff.HANDOFFS)
    second = handoff.outcomes(invalid, dispatch_rows, rows)
    assert all(
        not second[label].correct and second[label].finish == "invalid" and second[label].response_tokens == 3
        for label in handoff.HANDOFFS
    )
    summary = handoff.summarize(examples, dispatch_rows, rows)["domains"]["pooled"]
    assert sum(summary["invalid_action"].values()) == 1
    assert summary["counts"]["both"]["action_handoff"]["n"] == 1
    assert summary["counts"]["both"]["action_handoff"]["correct"] == 0
    assert summary["counts"]["both"]["control"]["correct"] == 1


def test_handoff_panel_does_not_depend_on_answer_keys():
    examples = example_pair()
    rows = {ex.branch.task(dispatch.Method.ACTION).id: response("A") for ex in examples}
    original = handoff.panels(examples, rows)
    changed = [replace(ex, truth=replace(ex.truth, amount="hidden", target="hidden", foil="hidden")) for ex in examples]
    assert handoff.panels(changed, rows) == original
