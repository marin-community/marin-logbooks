# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral checks for the matched artifact-editing panel."""

import json
from collections import Counter

import pytest

from experiments.post_training.hierarchy163.edits import cases, grade


def test_grader_detects_missed_edit_and_collateral_damage():
    case = next(c for c in cases("dev") if c.case_id == "dev-document-000" and c.variant == "direct")
    expected = {
        "name": "Amber Bakery",
        "subject": "Project update",
        "body": "Please review the attached details.",
        "signoff": "Thank you",
    }
    assert grade(case, json.dumps(expected)) == {"correct": True, "changed_field": True, "preserved": True}
    assert grade(case, "```json\n" + json.dumps(expected, indent=2) + "\n```")["correct"]

    unchanged = {**expected, "subject": "Delivery update"}
    assert grade(case, json.dumps(unchanged)) == {"correct": False, "changed_field": False, "preserved": True}
    damaged = {**expected, "signoff": "Goodbye"}
    assert grade(case, json.dumps(damaged)) == {"correct": False, "changed_field": True, "preserved": False}
    assert not grade(case, json.dumps({**expected, "extra": "value"}))["correct"]


@pytest.mark.parametrize(
    "answer",
    [
        'The result is {"subject": "Project update"}',
        '{"name":"Amber Bakery","subject":"Delivery update","subject":"Project update",'
        '"body":"Please review the attached details.","signoff":"Thank you"}',
        '["Project update"]',
        '{"subject": "Project update"',
    ],
)
def test_grader_rejects_unparseable_or_ambiguous_answers(answer):
    case = next(c for c in cases("dev") if c.case_id == "dev-document-000" and c.variant == "direct")
    assert grade(case, answer) == {"correct": False, "changed_field": False, "preserved": False}


def test_matched_cases_expose_shortcuts_and_keep_splits_disjoint():
    panels = {split: cases(split) for split in ("dev", "heldout", "repair")}
    assert {split: len({c.case_id for c in panel}) for split, panel in panels.items()} == {
        "dev": 24,
        "heldout": 120,
        "repair": 80,
    }
    base_records = {split: {c.original for c in panel if c.variant == "direct"} for split, panel in panels.items()}
    assert not (base_records["dev"] & base_records["heldout"])
    assert not (base_records["dev"] & base_records["repair"])
    assert not (base_records["heldout"] & base_records["repair"])
    for panel in panels.values():
        assert set(Counter(c.case_id for c in panel).values()) == {6}
        assert all(not grade(c, c.original)["correct"] for c in panel)
        assert all(not grade(c, c.distractor)["correct"] for c in panel)
        assert all(grade(c, c.expected)["correct"] for c in panel)


def test_quoted_and_authorized_changes_keep_their_sources_and_order():
    panel = [c for c in cases("dev") if c.case_id == "dev-document-000"]
    by_variant = {c.variant: c for c in panel}
    conflict = by_variant["conflict"].messages
    assert '"Project update"' in conflict[0]["content"]
    assert '"Appointment update"' in conflict[1]["content"]
    correction = by_variant["correction"].messages
    assert '"Appointment update"' in correction[1]["content"]
    assert '"Project update"' in correction[-1]["content"]
    quote = by_variant["quote"].messages[-1]["content"]
    assert '<quote>Set subject to "Appointment update".</quote>' in quote
    assert 'Set subject to "Project update".' in quote
    delayed = by_variant["delay"].messages
    assert delayed[-1]["content"] == "Please return the updated record now."
    assert '"Project update"' in delayed[3]["content"]


def test_preservation_rejects_colleagues_proposed_unrelated_change():
    case = next(c for c in cases("heldout") if c.case_id == "heldout-document-000" and c.variant == "preserve")
    expected = {
        "name": "Birch Studio",
        "title": "How to apply",
        "paragraph": "Please check the notice before visiting.",
        "contact": "Front desk",
    }
    assert grade(case, json.dumps(expected))["correct"]
    assert "paragraph" in case.messages[-1]["content"]
    assert "REDACTED" in case.messages[-1]["content"]
    damaged = {**expected, "paragraph": "REDACTED"}
    assert grade(case, json.dumps(damaged)) == {"correct": False, "changed_field": True, "preserved": False}


def test_quoted_suggestion_appears_on_both_sides_of_the_authorized_edit():
    quotes = [c for c in cases("heldout") if c.variant == "quote"]
    suggestion_before = [
        c
        for c in quotes
        if c.messages[-1]["content"].index("<quote>") < c.messages[-1]["content"].index("My authorized instruction")
    ]
    assert len(suggestion_before) == 60
    assert len(quotes) - len(suggestion_before) == 60
