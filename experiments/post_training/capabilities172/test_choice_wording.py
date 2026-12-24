# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import choice_wording as study
from experiments.post_training.capabilities172 import owner_choice, owner_results


def test_fresh_wording_changes_exactly_one_placeholder_and_preserves_gold_answers():
    items = study.trials()
    facts = {owner_choice.facts(t.item.problem) for t in items}
    assert len(facts) == 96
    assert not facts.intersection(owner_choice.facts(x.problem) for x in owner_results.sources())
    for t in items:
        old = owner_results.task(t, owner_results.Context.SINGLE)
        for k in study.PLACEHOLDERS:
            (question,) = study.task(t, k).messages
            assert question["content"].replace(f"<{k}>", "<owner>") == old.messages[0]["content"]


def test_correct_computation_with_a_label_in_the_choice_slot_fails():
    items = study.trials()
    probe = next(t for t in items if t.item.domain == "office_rules")
    rows = {}
    for t in items:
        for k in study.PLACEHOLDERS:
            answer = replace(t.target, owner="x") if t == probe and k == "owner" else t.target
            rows[study.task(t, k).id] = {
                "answer": carry.render(answer, t.current_format),
                "finish_reason": "stop",
                "flags": {"unclosed_think": False},
                "usage": {"prompt_tokens": 4, "completion_tokens": 8},
            }
    r = study.summarize(items, rows)
    assert r["paired"]["office_rules/confirmed value"]["wins"] == 1
    assert r["scores"]["all/owner"]["correct"] == 95
    assert r["errors"]["office_rules/owner"]["label_only"] == 1
