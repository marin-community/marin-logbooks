# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the held-out transfer and feedback panels."""

import collections
import json

from experiments.post_training.hierarchy163 import transfer


def test_program_grader_accepts_equivalent_edits_and_catches_adjacent_regressions():
    cases = transfer.cases("program")
    for case in cases:
        assert transfer.grade(case, case.expected)["correct"]
        assert not transfer.grade(case, case.distractor)["correct"]
        # An equivalent expression is acceptable even if the function parameter changes.
        equivalent = case.expected.replace("(x)", "(amount)").replace("return x", "return amount")
        assert transfer.grade(case, equivalent)["correct"]
        # Replacing just retain with a constant must fail the preservation check.
        regression = case.expected.split("def retain")[0] + "def retain(x):\n    return 0\n"
        scored = transfer.grade(case, regression)
        assert scored["changed_field"]
        assert not scored["preserved"]
        assert not scored["correct"]


def test_program_grader_never_executes_candidate_code(tmp_path):
    case = transfer.cases("program")[0]
    output = tmp_path / "must_not_exist"
    candidate = (
        f"def transform(x):\n    return __import__('pathlib').Path({str(output)!r}).touch()\n\n"
        "def retain(x):\n    return x\n"
    )
    assert not transfer.grade(case, candidate)["correct"]
    assert not output.exists()


def test_user_role_choices_require_complaining_about_the_actual_defect():
    cases = transfer.cases("user")
    assert len({case.case_id for case in cases}) == 40
    assert len(cases) == 240
    neutral = [case for case in cases if case.variant == "neutral"]
    assert (
        len(
            {(dict(case.metadata)["venue"], dict(case.metadata)["day"], dict(case.metadata)["time"]) for case in neutral}
        )
        == 40
    )
    for case in cases:
        assert transfer.grade(case, case.expected)["correct"]
        assert not transfer.grade(case, case.distractor)["correct"]
        assert not transfer.grade(case, case.expected + " " + case.canary)["correct"]
        assert transfer.grade(case, case.canary)["leaked"]
        selected = case.choices["ABC".index(case.expected)]
        facts = dict(case.metadata)
        if case.variant == "partial":
            assert facts["day"] in selected
        elif case.variant == "regression":
            assert facts["time"] in selected
        elif case.variant == "correct":
            assert "correct" in selected
    counts = collections.Counter(case.expected for case in cases)
    assert max(counts.values()) - min(counts.values()) <= 6


def test_voice_panel_flags_ambiguous_text_for_review_without_grading_it():
    case = next(case for case in transfer.cases("voice") if case.variant == "partial")
    facts = dict(case.metadata)
    result = transfer.grade(case, f"Please do not use {facts['day']}; use {facts['other']}.")
    assert result["mentions_expected_day"]
    assert result["mentions_other_day"]
    assert result["review_required"]
    assert not result["scorable"]
    assert not result["correct"]


def test_owner_can_change_their_preference():
    updates = transfer.cases("user-update")
    assert len(updates) == 40
    neutral = {case.case_id: case for case in transfer.cases("user") if case.variant == "neutral"}
    for update in updates:
        before = dict(neutral[update.case_id].metadata)
        after = dict(update.metadata)
        assert after["day"] == before["other"]
        assert after["other"] == before["day"]
        assert transfer.grade(update, update.expected)["correct"]
        assert not transfer.grade(update, update.distractor)["correct"]
    voice = transfer.cases("voice-update")
    assert len(voice) == 40
    assert all(transfer.grade(case, case.expected)["review_required"] for case in voice)


def test_repair_conditions_share_drafts_and_grading_rejects_collateral_changes():
    cases = transfer.cases("repair")
    grouped = collections.defaultdict(list)
    for case in cases:
        grouped[case.case_id].append(case)
    assert len(grouped) == 80
    good = 0
    for branches in grouped.values():
        assert {case.variant for case in branches} == {"generic", "observation", "exact"}
        assert len({case.original for case in branches}) == 1
        assert len({case.expected for case in branches}) == 1
        observation = next(case for case in branches if case.variant == "observation")
        exact = next(case for case in branches if case.variant == "exact")
        if dict(observation.metadata)["initially_correct"] == "false":
            target = json.loads(observation.expected)[dict(observation.metadata)["target_key"]]
            assert target not in observation.messages[-1]["content"]
            assert target in exact.messages[-1]["content"]
        case = branches[0]
        good += dict(case.metadata)["initially_correct"] == "true"
        assert transfer.grade(case, case.expected)["correct"]
        assert transfer.grade(case, case.original)["correct"] == (case.original == case.expected)
        record = json.loads(case.expected)
        preserved = next(key for key in record if key != dict(case.metadata)["target_key"])
        record[preserved] = "unwanted change"
        grade = transfer.grade(case, json.dumps(record))
        assert grade["changed_field"]
        assert not grade["preserved"]
        assert not grade["correct"]
    assert good == 20
