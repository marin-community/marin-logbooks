# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The P1 outcome index follows screened replacements without double-counting."""

import json

import pytest
from p1_driver import active_cohorts
from p1_monitor import snapshot
from p1_screened_source_audit import finding
from rigging.filesystem.storage_path import StoragePath


def write(path, data):
    path.write_text(json.dumps(data))


def test_quarantined_accept_stays_excluded_until_screened_replacement(tmp_path):
    root = StoragePath(str(tmp_path))
    chat = root / "chat"
    original = chat / "v11-fresh-ifbench-deepseek-01/ifbench/104/status.json"
    replacement = root / "screened-source-recovery/checked/ifbench/104/status.json"
    accepted = {"terminal": "accepted", "difficulty": {"band": "TOO_EASY"}}
    write(original, accepted)
    previous = {}
    assert snapshot(root, "chat", previous, runs=chat)["outcomes"] == {"accepted": 1}
    write(
        root / "protocol/screened-source-quarantine.json",
        {"slots": [{"original_status": str(original)}]},
    )
    assert snapshot(root, "chat", previous, runs=chat)["outcomes"] == {}
    write(
        root / "protocol/screened-source-recovery.json",
        {"slots": [{"original_status": str(original), "replacement_status": str(replacement)}]},
    )
    write(replacement, {"terminal": "accepted", "difficulty": {"band": "IN_BAND"}})
    corrected = snapshot(root, "chat", previous, runs=chat)
    assert corrected["outcomes"] == {"accepted": 1}
    assert corrected["accepted_difficulty"] == {"IN_BAND": 1}
    assert list(previous) == [str(original)]


def test_resume_skips_quarantined_cohort_and_keeps_other_cohort_names(tmp_path):
    root = StoragePath(str(tmp_path))
    chat = root / "chat"
    ifbench = ("ifbench", "deepseek", None)
    mrcr = ("mrcr", "deepseek", None)
    cohorts = {
        ifbench: [str(root / "ifbench/slot-104.proposal.json")],
        mrcr: [str(root / "mrcr/slot-407.proposal.json")],
    }
    original = chat / "v11-fresh-ifbench-deepseek-01/ifbench/104/status.json"
    write(
        root / "protocol/screened-source-quarantine.json",
        {"slots": [{"original_status": str(original)}]},
    )
    effective = active_cohorts(chat, "v11-fresh", cohorts)
    assert list(effective) == [ifbench, mrcr]
    assert effective == {ifbench: [], mrcr: cohorts[mrcr]}
    cohorts[ifbench].append(str(root / "ifbench/slot-105.proposal.json"))
    with pytest.raises(ValueError, match="complete original cohort"):
        active_cohorts(chat, "v11-fresh", cohorts)


def test_ifbench_source_names_must_be_registered_in_the_assigned_namespace():
    evidence = {"capability_category": "count", "registered_constraints": ["paragraphs:number_paragraphs"]}
    assert finding("ifbench", evidence, None) == "invalid_assigned_namespace_evidence"
    evidence["registered_constraints"] = ["count:lowercase_counting"]
    assert finding("ifbench", evidence, None) is None
