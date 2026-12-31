# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import compact, edits, meaning, screen


def test_generic_check_changes_only_the_final_reminder_and_keeps_an_ambiguous_user_request():
    case = edits.edit_case(edits.Rule.REVOKE, 1, True, screen.Prompt.DECIDE)
    original = compact.compact(case.task, compact.Layout.REPEAT)
    generic = meaning.request(case, meaning.Variant.CHECK)
    diagnostic = meaning.request(case, meaning.Variant.DEFINITIONS)
    assert generic.messages[:-1] == original.messages[:-1]
    assert "Keep just the change" in generic.messages[1]["content"]
    assert "All my other changes still stand" in diagnostic.messages[1]["content"]
    assert generic.messages[-1]["role"] == "system"
    assert case.section not in generic.messages[-1]["content"]


def test_field_definitions_never_supply_a_value_or_identify_the_correct_decision():
    left, right = [screen.trial(screen.Skill.SOURCE, 2, changed, screen.Prompt.DECIDE) for changed in (False, True)]
    a, b = [meaning.request(t, meaning.Variant.DEFINITIONS) for t in [left, right]]
    assert a.messages[0] == b.messages[0] == a.messages[-1]
    assert a.messages[1] != b.messages[1]
    assert "routed through" in a.messages[0]["content"]
    assert all(value not in a.messages[0]["content"] for value in (*left.expected, *right.expected))
