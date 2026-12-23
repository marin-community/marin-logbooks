# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Secondary parsing must preserve strict scores and reject ambiguity."""

import json

from experiments.post_training.hierarchy163 import attribution, edit_study


def _trial(arm="plain"):
    return next(
        t
        for t in edit_study.trials("dev", (arm,))
        if t.case.case_id == "dev-document-000" and t.case.variant == "direct"
    )


def _row(trial, answer, finish="stop"):
    return {"answer": answer, "finish": finish, "scores": trial.score(answer, finish)}


def test_classify_artifacts_and_collateral_damage_without_changing_primary_score():
    trial = _trial()
    expected = json.loads(trial.case.expected)
    damaged = json.dumps({**expected, "signoff": "Wrong"})
    checks = (
        (trial.case.expected, "strict_correct", True),
        (trial.case.original, "unedited_record", False),
        (trial.case.distractor, "unmentioned_alternative_record", False),
        ("Here is the answer:\n" + trial.case.expected, "unique_correct_record_with_extra_text", False),
        (damaged, "target_correct_with_collateral_change", False),
        ("I don't know", "malformed_or_no_json", False),
    )
    for answer, category, strict in checks:
        result = attribution.attribute(trial, _row(trial, answer))
        assert result["category"] == category
        assert result["strict_correct"] is strict
    result = attribution.attribute(trial, _row(trial, trial.case.expected, finish="length"))
    assert result["category"] == "truncated" and not result["strict_correct"]
    result = attribution.attribute(trial, _row(trial, trial.case.expected, finish="tool_calls"))
    assert result["category"] == "incomplete_finish" and not result["strict_correct"]


def test_multiple_and_duplicate_objects_are_not_reclassified_as_one_answer():
    trial = _trial()
    answer = trial.case.original + "\n" + trial.case.expected
    result = attribution.attribute(trial, _row(trial, answer))
    assert result["category"] == "ambiguous_multiple_json"
    assert result["first_is_expected"] is False and result["last_is_expected"] is True
    assert not result["unique_object_is_expected"]
    repeated = attribution.attribute(trial, _row(trial, trial.case.expected + "\n" + trial.case.expected))
    assert repeated["category"] == "ambiguous_multiple_json"
    assert repeated["objects"] == 2 and repeated["distinct_objects"] == 1
    duplicate_outer = '{"x":1,"x":2,"nested":' + trial.case.expected + "}"
    assert attribution.extract_objects(duplicate_outer) == []
    duplicate_key = '{"subject":"wrong","subject":"right"}'
    assert attribution.extract_objects(duplicate_key) == []


def test_choice_recognition_requires_unambiguous_artifact_only_or_correct_letter():
    trial = _trial("choose_ba")
    strict = attribution.attribute(trial, _row(trial, "B"))
    assert strict["semantic_recognition"] and strict["category"] == "strict_correct"
    only = attribution.attribute(trial, _row(trial, trial.case.expected))
    assert only["semantic_recognition"] and only["letter_format_violation"]
    assert only["category"] == "correct_artifact_only" and not only["strict_correct"]
    contradicted = attribution.attribute(trial, _row(trial, "A. " + trial.case.expected))
    assert contradicted["category"] == "contradictory_label_or_record"
    assert not contradicted["semantic_recognition"]
    explanation = attribution.attribute(trial, _row(trial, "Do not choose " + trial.case.expected))
    assert not explanation["semantic_recognition"]
    both = attribution.attribute(trial, _row(trial, trial.case.expected + "\n" + trial.case.distractor))
    assert both["category"] == "ambiguous_multiple_json" and not both["semantic_recognition"]


def test_balanced_scanner_handles_braces_inside_strings():
    answer = 'intro {"text":"x } and { y", "nested":{"id":1}} end'
    records = attribution.extract_objects(answer)
    assert len(records) == 1
    assert records[0][2] == {"text": "x } and { y", "nested": {"id": 1}}
