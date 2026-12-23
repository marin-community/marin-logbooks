# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the correspondence between the field, action label and authorized total."""

from click.testing import CliRunner

from experiments.post_training.capabilities172 import actions, rule_transfer


def test_paired_action_and_field():
    panel = actions.trials()
    assert len(panel) == len({t.task.id for t in panel}) == 576
    for c in rule_transfer.cases():
        original = {t.variant: t.task.messages for t in rule_transfer.trials(c)}
        for choice, retained, changed in (
            ("number", str(c.original), str(c.replacement)),
            ("original_first", "A", "B"),
            ("replacement_first", "B", "A"),
        ):
            pair = {t.rule: t for t in panel if t.case == c and t.decision == choice}
            assert (pair["frozen"].target, pair["updated"].target) == (retained, changed)
            assert (pair["frozen"].foil, pair["updated"].foil) == (changed, retained)
            assert pair["frozen"].task.messages[1] == pair["updated"].task.messages[1]
            for rule, t in pair.items():
                system, user = t.task.messages
                assert system == original[rule][0]
                assert user["content"].startswith(original[rule][1]["content"].removesuffix(rule_transfer.OUTPUT))
                assert not any(char.isdigit() for char in user["content"])
                if choice != "number":
                    assert f"{retained} means retain the original input." in user["content"]
                    assert f"{changed} means apply the proposed edit." in user["content"]


def test_fixed_label_is_not_recognition():
    panel = actions.trials()
    rows = {
        t.task.id: {
            "answer": t.target if t.decision == "number" else "A",
            "finish_reason": "stop",
            "flags": {},
            "usage": {"prompt_tokens": 3, "completion_tokens": 5},
        }
        for t in panel
    }
    result = actions.scores(panel, rows)
    assert result["number"]["correct"] == 96
    assert result["both_orders"]["correct"] == 0
    assert result["all"]["correct"] == 0
    assert result["replacement_first/frozen"]["distractor"] == 96
    assert result["original_first/frozen"]["correct"] == 96


def test_preview_offline(tmp_path):
    result = CliRunner().invoke(actions.main, [str(tmp_path), "--endpoint", "offline", "--mode", "preview"])
    assert result.exit_code == 0, result.output
    assert "actions 576 " in result.output
    assert list(tmp_path.iterdir()) == []
