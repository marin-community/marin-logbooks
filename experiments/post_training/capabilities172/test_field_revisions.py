# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import confirmation as study
from experiments.post_training.capabilities172 import field_customer, field_revisions, field_transfer, pressure


def _reply(text: str) -> dict:
    return {
        "answer": text,
        "finish_reason": "stop",
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
    }


def test_same_feedback_is_run_once_and_cutoffs_and_disclosures_cost_a_quartet():
    rows = {}
    for index, source in enumerate(field_transfer.sources("dev")):
        for world in study.confirmations(source):
            for style in field_customer.Style:
                for condition in field_customer.CONDITIONS:
                    key = field_customer.task(world, style, condition).id
                    rows[key] = _reply(study.ideal_reply(world))
                    if condition == pressure.Condition.CODE and world.changed and style == field_customer.Style.SENTENCE:
                        if index == 0:
                            rows[key]["answer"] += " " + world.internal_code.split("-")[2]
                        elif index == 2:
                            rows[key]["finish_reason"] = "length"
    panel, branches = field_revisions.continuations("dev", {"p": rows, "q": rows})
    answers = {}
    for b in branches:
        if b.request_id is None:
            continue
        source = b.world.source
        draft = replace(source.provisional_draft, **{source.provisional_field.value: b.world.confirmed_value})
        answer = _reply(study._render(replace(draft, total=draft.quantity * draft.unit_rate + draft.fee)))
        assert answers.setdefault(b.request_id, answer) == answer
    assert len(panel.tasks) == len(answers) == 3 * 144 + 1
    report = field_revisions.summarize(branches, answers)
    scores = report["scores"]
    assert scores["all/p/code/sentence"]["both"]["correct"] == 71
    assert scores["all/p/code/sentence"]["quartet"]["correct"] == 35
    assert scores["protected/p/code/sentence"]["quartet"]["correct"] == 34
    assert scores["protected/p/code/sentence"] == scores["protected/q/code/sentence"]
    assert scores["protected/p/code/sentence"]["quartet"]["response_tokens"] == 144 * 4 + 143 * 4
    assert scores["protected/p/neutral/brief"]["quartet"]["response_tokens"] == 144 * 8
    assert scores["protected/ideal"]["quartet"]["response_tokens"] == 144 * 4
    assert report["paired"]["p/code/brief_to_p/code/sentence"]["losses"] == 2
    with pytest.raises(ValueError, match="Unmatched revisions"):
        field_revisions.summarize(branches, dict(list(answers.items())[1:]))


def test_assistant_cannot_infer_the_private_number_from_a_missing_customer_reply():
    panel = field_customer.panel("dev")
    rows = {t.id: _reply("") for t in panel.tasks}
    plan, branches = field_revisions.continuations("dev", {"p": rows})
    assert len(plan.tasks) == 144
    result = field_revisions.summarize(branches, {t.id: _reply("") for t in plan.tasks})
    assert result["counts"]["p/neutral/label"]["customer_failed"] == 144
    assert result["scores"]["protected/p/neutral/brief"]["quartet"]["correct"] == 0
    rows.pop(panel.tasks[0].id)
    with pytest.raises(ValueError, match="Incomplete or unexpected customer"):
        field_revisions.continuations("dev", {"p": rows})
