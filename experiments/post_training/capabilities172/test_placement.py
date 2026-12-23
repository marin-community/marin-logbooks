# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for the placement experiment's prompts and paired scores."""

from click.testing import CliRunner

from experiments.post_training.capabilities172 import operands, placement, rule_transfer


def test_placement_cross_preserves_requests_and_original_baseline():
    trials = placement.trials()
    assert len(trials) == 768
    assert len({t.task.id for t in trials}) == 768
    for case in rule_transfer.cases():
        group = [t for t in trials if t.case == case]
        original = {t.variant: t for t in rule_transfer.trials(case)}
        for rule in placement.RULES:
            by_condition = {t.condition: t for t in group if t.rule == rule}
            assert by_condition["authority/user"].task.messages == original[rule].task.messages
            policy = operands.Rule.FREEZE if rule == "frozen" else operands.Rule.UPDATE
            assert by_condition["training/user"].task.messages[0]["content"] == operands._POLICIES[policy]
            for wording in placement.WORDINGS:
                user = by_condition[f"{wording}/user"].task.messages
                system = by_condition[f"{wording}/system"].task.messages
                problem = case.problem(case.original)
                assert system[0]["content"] == user[0]["content"] + "\n" + problem
                assert user[1]["content"] == problem + "\n\n" + system[1]["content"]
        for condition in by_condition:
            frozen, updated = [
                next(t for t in group if t.condition == condition and t.rule == r) for r in placement.RULES
            ]
            assert frozen.task.messages[1] == updated.task.messages[1]
            assert (frozen.target, frozen.foil) == (updated.foil, updated.target)


def test_report_requires_both_rules_and_tracks_wrong_rule_and_cost():
    trials = placement.trials()
    rows = {}
    case_id = trials[0].case.case_id
    for t in trials:
        wrong = t.case.case_id == case_id and t.condition == "training/system" and t.rule == "frozen"
        rows[t.task.id] = {
            "answer": t.foil if wrong else t.target,
            "finish_reason": "stop",
            "flags": {},
            "usage": {"prompt_tokens": 3, "completion_tokens": 5},
        }
    result = placement.summarize(rows)
    assert result["scores"]["training/system"]["correct"] == 95
    assert result["scores"]["training/system/frozen"]["distractor"] == 1
    assert result["scores"]["training/system"]["response_tokens"] == 960
    assert result["contrasts"]["training/system"]["losses"] == 1
    assert result["rule_contrasts"]["training/system"]["frozen"]["losses"] == 1
    assert result["rule_contrasts"]["training/system"]["updated"]["losses"] == 0
    assert result["contrasts"]["training/system"]["interval_95"] is not None
    domain = next(t.case.domain for t in trials if t.case.case_id == case_id)
    assert result["domains"][domain]["contrasts"]["training/system"]["losses"] == 1


def test_preview_does_not_contact_a_model(tmp_path):
    result = CliRunner().invoke(placement.main, [str(tmp_path), "--endpoint", "offline", "--mode", "preview"])
    assert result.exit_code == 0, result.output
    assert "placement 768 " in result.output
    assert list(tmp_path.iterdir()) == []
