# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import invoice, quantity


def test_terms_can_move_without_changing_the_order_or_the_rule():
    examples = invoice.cases(8035, 2)
    groups = quantity.tasks(examples)
    by_id = {(t.request.case_id, t.request.rule): t for t in groups["repeat"]}
    for name, group in groups.items():
        for item in group:
            r = item.request
            old = by_id[r.case_id, r.rule]
            assert r.facts.split("\n\n")[1] == old.request.facts.split("\n\n")[1]
            assert item.amount == old.amount and item.target == old.target
            if name == "near":
                assert sorted(r.facts.split()) == sorted(old.request.facts.split())
            if name == "short":
                assert "credits" not in r.facts and "posters" in r.facts
            if name in ("no_waiver", "receipt"):
                assert r.level == "upper" and "waived" not in r.facts


def test_upper_contrast_conditions_on_the_matching_subset():
    groups = quantity.tasks(invoice.cases(8035, 2))
    rows = {}
    for label, group in groups.items():
        for item in group:
            r = item.request
            value = (
                item.amount if label != "repeat" or r.rule == "update" else next(n for n in r.clean if n != item.amount)
            )
            rows[r.task(label, r.select).id] = {
                "answer": value,
                "finish_reason": "stop",
                "flags": {},
                "usage": {"prompt_tokens": 100, "completion_tokens": 2},
            }
    scores = quantity.measure(groups, rows)
    assert scores["repeat"]["scores"]["both"]["correct"] == 0
    assert scores["no_waiver"]["paired"]["wins"] == 2
    assert scores["near"]["paired"]["wins"] == 6
