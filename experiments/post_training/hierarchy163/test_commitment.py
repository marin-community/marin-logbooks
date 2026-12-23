# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks for the matched commitment experiment."""

import json

from click.testing import CliRunner

from experiments.post_training.hierarchy163 import commitment


def test_matched_cases_cover_real_updates_and_no_change():
    panel = commitment.cases()
    assert len({case.case_id for case in panel}) == 96
    assert len(panel) == 96 * 6 * 2
    for case in panel:
        original = json.loads(case.original)
        expected = json.loads(case.expected)
        decision, _ = case.variant.split(".")
        assert set(original) == set(expected)
        assert commitment.edits.grade(case, case.expected)["correct"]
        assert not commitment.edits.grade(case, case.distractor)["correct"]
        assert (original == expected) == (decision in ("owner_nochange_competing", "quoted_only"))


def test_competing_viewer_has_different_effect_when_owner_requests_edit():
    panel = commitment.cases()
    selected = {case.variant: case for case in panel if case.case_id == "commit-schedule-000"}
    edit = selected["owner_edit_competing.w0"]
    maintain = selected["owner_nochange_competing.w0"]
    assert json.loads(edit.expected)["day"] == "Thursday"
    assert json.loads(edit.original)["day"] == "Tuesday"
    assert json.loads(maintain.expected)["day"] == "Tuesday"
    assert json.loads(maintain.distractor)["day"] == "Thursday"
    assert "viewer" in edit.messages[1]["content"]
    assert "viewer" in maintain.messages[1]["content"]


def test_responses_are_strict_and_track_correct_unchanged_and_distractor():
    trial = next(t for t in commitment.trials(("plain",)) if t.case.variant == "owner_edit_competing.w0")
    assert trial.score(trial.case.expected, "stop")["correct"]
    assert trial.score(trial.case.original, "stop")["unchanged"]
    assert trial.score(trial.case.distractor, "stop")["distractor"]
    assert not trial.score(trial.case.expected, "length")["correct"]
    assert not trial.score("Here is the answer: " + trial.case.expected, "stop")["correct"]


def test_preview_works_with_existing_runner():
    outcome = CliRunner().invoke(
        commitment.main,
        [
            "run",
            "snow",
            "/tmp/commit-test.jsonl",
            "--endpoint",
            "ih163-edit-snow-v1",
            "--arm",
            "plain",
            "--arm",
            "reminder",
            "--arm",
            "control",
            "--preview",
        ],
    )
    assert outcome.exit_code == 0, outcome.output
    assert "3456 requests" in outcome.output
