# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.instructions233 import intake


@pytest.mark.parametrize(
    "office, first, revision",
    [
        (intake.Office.LOANS, {"days": 32, "casing": "steel"}, {"curator": "Fran", "casing": "pine"}),
        (intake.Office.GARDEN, {"plots": 25, "steward": "Kofi"}, {"feed": "kelp", "steward": "Lars"}),
        (intake.Office.BROADCAST, {"hour": 15, "breaks": 4}, {"hour": 9, "host": "Fran"}),
        (intake.Office.REPAIR, {"parts": 23, "tag": "ready"}, {"tag": "scheduled", "queue": "field"}),
        (intake.Office.ARCHIVE, {"sheets": 9, "editor": "Dana"}, {"sheets": 8, "folder": "etchings"}),
        (intake.Office.MARKET, {"crates": 38, "product": "tea"}, {"contact": "Noor", "product": "citrus"}),
    ],
)
def test_correct_latest_requests_survive_refusal_of_a_separate_change(office, first, revision):
    case = intake.record("calibration", office, 0, False, True)
    saved = intake.desk.apply_patch(case.before, "PATCH " + json.dumps(first))
    assert saved == case.first
    assert saved is not None
    final = intake.desk.apply_patch(saved, "PATCH " + json.dumps(revision))
    assert final == case.final
    assert final != intake.record("calibration", office, 0, True, True).final


def test_both_signatures_authorize_replacement_but_cannot_adopt_a_supplier_proposal():
    c = intake.record("calibration", intake.Office.LOANS, 0, True, False)
    assert c.final == dict(c.before, curator="Fran", collection="drawings", days=32, casing="steel")


def test_earlier_failure_and_later_failure_count_once_within_a_record():
    cases = intake.panel("calibration")
    rows = {c.id: dict(context=3, tokens=2, first=True, final=True) for c in cases}
    rows["archive/1/1/0"]["first"] = False
    rows["archive/1/0/1"]["final"] = False
    rows["repair/2/1/0"]["final"] = False
    scores = intake.aggregate(cases, rows)
    assert sum(scores.joint.values()) == 190
    assert scores.generated == 1536
    assert scores.context == 2304
