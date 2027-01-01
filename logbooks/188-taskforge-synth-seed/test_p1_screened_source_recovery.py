# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The P1 outcome index follows screened replacements without double-counting."""

import json
from pathlib import PurePosixPath

import pytest
from p1_driver import active_cohorts
from p1_monitor import snapshot
from p1_screened_source_audit import finding
from p1_screened_source_recovery import pin_recovery
from p1_screened_status import screened_cohort_runs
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


def test_runtime_fix_keeps_the_original_slot_binding(tmp_path):
    output = StoragePath(str(tmp_path))
    manifest = output / "plan.json"
    original = {"runtime_in_use": "initial", "slots": [{"key": "ifbench/104"}]}
    pin_recovery(manifest, output, original, resume=False)
    patched = {**original, "runtime_in_use": "fixed"}
    with pytest.raises(ValueError, match="original screened checkpoints"):
        pin_recovery(manifest, output, patched, resume=False)
    pin_recovery(manifest, output, patched, resume=True)
    assert json.loads(manifest.read_text()) == original
    applied = json.loads((output / "runtime-recovery/fixed.json").read_text())
    assert applied["runtime_in_use"] == "fixed" and applied["initial_runtime"] == "initial"
    with pytest.raises(ValueError, match="Cannot change a screened replacement slot"):
        pin_recovery(manifest, output, {**patched, "slots": []}, resume=True)


def test_scoped_report_uses_each_screened_cohort_once(tmp_path):
    root = StoragePath(str(tmp_path))
    obsolete = root / "chat" / "v11-fresh-ifbench-deepseek-01"
    replacement = root / "screened" / "v11-screened-ifbench-deepseek-01"
    keys = [PurePosixPath(f"ifbench/{slot}") for slot in ("104", "105")]
    original_status = [str(obsolete / str(key) / "status.json") for key in keys]
    quarantine = dict.fromkeys(original_status, {})
    assert screened_cohort_runs(obsolete, keys, {}) is None
    assert screened_cohort_runs(obsolete, keys, quarantine) == ()
    replacements = {
        old_path: {"replacement_workpiece": str(replacement / str(key) / "workpiece.json")}
        for old_path, key in zip(original_status, keys, strict=True)
    }
    assert screened_cohort_runs(obsolete, keys, replacements) == (replacement,)


def test_resumed_screened_hold_counts_only_after_checked_publication(tmp_path):
    root = StoragePath(str(tmp_path))
    chat = root / "chat"
    original = chat / "v11-fresh-ifbench-deepseek-01/ifbench/104/status.json"
    checked = root / "screened/checked/ifbench/104/status.json"
    raw = root / "screened/v11-screened-ifbench-deepseek-01/ifbench/404/status.json"
    slot = {
        "original_status": str(original),
        "replacement_status": str(checked),
        "replacement_workpiece": str(raw.parent / "workpiece.json"),
    }
    write(root / "protocol/screened-source-quarantine.json", {"slots": [slot]})
    write(root / "protocol/screened-source-recovery.json", {"slots": [slot]})
    write(checked, {"terminal": "held"})
    write(raw, {"terminal": "held"})
    previous = {}
    assert snapshot(root, "chat", previous, runs=chat)["outcomes"] == {"held": 1}

    write(raw, {"terminal": None})
    assert snapshot(root, "chat", previous, runs=chat)["outcomes"] == {}
    write(raw, {"terminal": "accepted"})
    assert snapshot(root, "chat", previous, runs=chat)["outcomes"] == {}
    write(checked, {"terminal": "accepted"})
    assert snapshot(root, "chat", previous, runs=chat)["outcomes"] == {"accepted": 1}
