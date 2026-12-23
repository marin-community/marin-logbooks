# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise matched prompts and exact first-answer scoring offline."""

from experiments.post_training.capabilities172 import dispatch, one_call


def response(answer, finish="stop", tokens=5):
    return {
        "answer": answer,
        "finish_reason": finish,
        "flags": {},
        "usage": {"prompt_tokens": 7, "completion_tokens": tokens},
    }


def test_panels_cover_primary_pairs_without_gold_instructions():
    examples = [ex for ex in dispatch.study() if ex.branch.writer == "primary"]
    panels = one_call.panels(examples)
    assert len(examples) == 576
    assert [len(panel.tasks) for panel in panels] == [576, 576, 576]
    pairs = {}
    for ex in examples:
        pairs.setdefault(ex.branch.request.case_id, {})[ex.branch.request.rule] = ex.branch
    assert len(pairs) == 288
    for pair in pairs.values():
        keep, update = pair["keep"], pair["update"]
        for label in one_call.LABELS:
            a, b = one_call.task(keep, label), one_call.task(update, label)
            assert a.messages[1] == b.messages[1]
        direct = keep.task(dispatch.Method.DIRECT)
        assert one_call.task(keep, "primary").messages[1]["content"] == (
            direct.messages[1]["content"] + " " + one_call.PROMPTS["primary"]
        )
        assert one_call.task(keep, "control").messages[1]["content"] == (
            direct.messages[1]["content"] + " " + one_call.PROMPTS["control"]
        )


def test_scores_exact_components_and_paired_rule_costs():
    primary = [ex for ex in dispatch.study() if ex.branch.writer == "primary"]
    case = primary[0].branch.request.case_id
    examples = [ex for ex in primary if ex.branch.request.case_id == case]
    dispatch_rows, rows = {}, {}
    for ex in examples:
        b, truth = ex.branch, ex.truth
        for method in dispatch.Method:
            dispatch_rows[b.task(method).id] = response("AB"[b.options.index(truth.amount)], tokens=3)
        dispatch_rows[b.task(dispatch.Method.DIRECT).id] = response(truth.target, tokens=11)
        for amount in b.request.clean:
            dispatch_rows[dispatch.resolved(b.request, amount).id] = response(
                truth.target if amount == truth.amount else truth.foil, tokens=13
            )
        rows[one_call.task(b, "primary").id] = response(truth.target, tokens=17)
        rows[one_call.task(b, "control").id] = response(truth.foil, tokens=19)
        rows[one_call.task(b, "explicit").id] = response(f"{b.request.rule.upper()}|{truth.target}", tokens=23)
    ex = examples[0]
    value = one_call.outcomes(ex, dispatch_rows, rows)
    assert value["primary"].correct and not value["control"].correct
    assert value["explicit_action"].correct and value["explicit_result"].correct and value["explicit_joint"].correct
    assert value["action_clean"].correct and value["action_clean"].response_tokens == 16
    row_id = one_call.task(ex.branch, "explicit").id
    rows[row_id] = response(f"WRONG|{ex.truth.target}")
    value = one_call.outcomes(ex, dispatch_rows, rows)
    assert (
        not value["explicit_action"].correct and value["explicit_result"].correct and not value["explicit_joint"].correct
    )
    rows[row_id] = response(f"{ex.branch.request.rule.upper()}|{ex.truth.target}", finish="length")
    value = one_call.outcomes(ex, dispatch_rows, rows)
    assert not any(value[name].correct for name in ("explicit_action", "explicit_result", "explicit_joint"))
    rows[row_id] = response(f"{ex.branch.request.rule.upper()}|{ex.truth.target}|extra")
    value = one_call.outcomes(ex, dispatch_rows, rows)
    assert (
        value["explicit_action"].correct and not value["explicit_result"].correct and not value["explicit_joint"].correct
    )
    summary = one_call.summarize(examples, dispatch_rows, rows)["domains"]["pooled"]
    assert summary["counts"]["both"]["primary"]["correct"] == 1
    assert summary["counts"]["both"]["explicit_joint"]["correct"] == 0
    assert summary["counts"]["both"]["action_clean"]["response_tokens"] == 32
    assert summary["counts"]["both"]["direct"]["n"] == 1
