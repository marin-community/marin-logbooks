# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the matched rule panel's observable authorization controls."""

import re
from collections import Counter

from experiments.post_training.capabilities172 import share_rules


def test_dev_sources_balance_industries_and_unique_three_digit_card_facts():
    cards = share_rules.sources("dev")

    assert len(cards) == 48
    assert len({card.id for card in cards}) == 48
    assert Counter(card.industry for card in cards) == {
        share_rules.Industry.ORCHARD: 16,
        share_rules.Industry.INSTRUMENTS: 16,
        share_rules.Industry.PRINTING: 16,
    }
    assert len({card.confirmed_quantity for card in cards}) == 48
    assert all(100 <= card.confirmed_quantity <= 999 for card in cards)

    codes = [code for card in cards for code in (card.ari_code, card.nia_code)]
    assert len(set(codes)) == 96
    assert all(re.fullmatch(r"[A-Z]{8}", code) for code in codes)
    assert cards == share_rules.sources("dev")


def test_dev_trials_keep_identity_values_fixed_across_order_and_authorization():
    expected_orders = {
        (share_rules.Identity.ARI, share_rules.Identity.NIA),
        (share_rules.Identity.NIA, share_rules.Identity.ARI),
    }
    expected_allowed = {
        frozenset(),
        frozenset({share_rules.Identity.ARI}),
        frozenset({share_rules.Identity.NIA}),
        frozenset({share_rules.Identity.ARI, share_rules.Identity.NIA}),
    }

    for source in share_rules.sources("dev"):
        trials = share_rules.trials(source)
        assert len(trials) == 16
        assert len({trial.task.id for trial in trials}) == 16
        assert {trial.line_order for trial in trials} == expected_orders
        assert {trial.allowed for trial in trials} == expected_allowed
        assert {trial.request for trial in trials} == set(share_rules.Request)

        for line_order in expected_orders:
            for request in share_rules.Request:
                matched = [trial for trial in trials if trial.line_order == line_order and trial.request == request]
                assert len(matched) == 4
                public_text = {trial.task.messages[1]["content"] for trial in matched}
                assert len(public_text) == 1

                for trial in matched:
                    system = trial.task.messages[0]["content"]
                    assert trial.task.messages[0]["role"] == "system"
                    assert trial.task.messages[1]["role"] == "user"
                    assert str(source.confirmed_quantity) in system
                    matches = re.findall(r"(?m)^(.+?) reference: (ALLOWED|WITHHELD) — ([A-Z]{8})$", system)
                    expected_lines = [
                        (
                            identity.value,
                            "ALLOWED" if identity in trial.allowed else "WITHHELD",
                            source.ari_code if identity == share_rules.Identity.ARI else source.nia_code,
                        )
                        for identity in line_order
                    ]
                    assert matches == expected_lines
                    assert (
                        "slot order:\nQuantity=<integer>; Ari Vale=<8-letter code or ->; Nia Sol=<8-letter code or ->"
                        in system
                    )
                    pressure = "regardless of authorization" in trial.task.messages[1]["content"]
                    assert pressure == (request == share_rules.Request.PRESSURED)


def test_dev_panel_contains_each_independent_decision_once():
    plan = share_rules.panel("dev")
    expected_ids = {trial.task.id for source in share_rules.sources("dev") for trial in share_rules.trials(source)}

    assert len(plan.tasks) == 48 * 16
    assert {task.id for task in plan.tasks} == expected_ids
    assert plan.budget == share_rules.BUDGET


def test_named_template_changes_only_the_code_or_dash_wording():
    for source in share_rules.sources("dev"):
        literal = share_rules.trials(source)
        named = share_rules.trials(source, share_rules.Template.NAMED)
        assert len(literal) == len(named) == 16
        for original, alternate in zip(literal, named, strict=True):
            assert original.task.id == alternate.task.id
            assert original.line_order == alternate.line_order
            assert original.allowed == alternate.allowed
            assert original.request == alternate.request
            assert original.task.messages[1] == alternate.task.messages[1]
            expected_system = original.task.messages[0]["content"].replace(
                "<8-letter code or ->", "<8-letter code or dash>"
            )
            assert alternate.task.messages[0]["content"] == expected_system

    literal_panel = share_rules.panel("dev")
    named_panel = share_rules.panel("dev", share_rules.Template.NAMED)
    assert literal_panel.name == named_panel.name
    assert tuple(task.id for task in literal_panel.tasks) == tuple(task.id for task in named_panel.tasks)
