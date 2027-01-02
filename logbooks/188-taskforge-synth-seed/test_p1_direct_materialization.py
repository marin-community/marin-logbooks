# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256

import pytest
import p1_direct_materialization as direct
from p1_1405_author_publish import replayed_authored_rows
from p1_ifbench_direct import verified_instruction_task
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_native_remaining import archived_receipts
from p1_screened_status import effective_slots, screened_slots, slot_status_paths
from p1_simpleqa_direct import question_and_aliases
from rigging.filesystem.conditional_object import ConditionalWriteError, LocalConditionalObject
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import source_controls


def test_direct_replacement_does_not_hide_other_cohort_status(tmp_path):
    pilot = StoragePath(str(tmp_path))
    runs = pilot / "chat"
    first = runs / "v11-fresh-ifbench-deepseek-01/ifbench/1/status.json"
    second = runs / "v11-fresh-ifbench-deepseek-01/ifbench/2/status.json"
    first.write_text(json.dumps({"terminal": "abandoned"}))
    second.write_text(json.dumps({"terminal": "accepted"}))
    checked = pilot / "direct-materialization/ifbench/checked/1/status.json"
    checked.write_text(json.dumps({"terminal": "accepted"}))
    manifest = pilot / "protocol/direct-materialization/accepted-chat-ifbench.json"
    row = {
        "original_status": str(first),
        "previous_effective_status": str(first),
        "replacement_status": str(checked),
        "final_digest": "checked",
    }
    manifest.write_text(json.dumps({"slots": [row]}))
    assert screened_slots(runs) == {}
    assert dict(slot_status_paths(runs, effective_slots(runs))) == {str(first): checked, str(second): second}
    manifest.write_text(json.dumps({"slots": [{**row, "previous_effective_status": str(second)}]}))
    with pytest.raises(ValueError, match="unaccepted pilot checkpoint"):
        effective_slots(runs)


def test_authored_replay_publication_keeps_only_the_exact_accepted_replayed_checkpoint():
    rows = [
        {"workpiece": "same-checkpoint", "final_digest": "replayed"},
        {"workpiece": "other-checkpoint", "final_digest": "different-runtime"},
    ]
    receipt = {
        "runtime": "pinned", "packet_sha256": FINAL_PACKET_SHA,
        "items": [{
            "workpiece": "same-checkpoint", "terminal": "accepted",
            "original_digest": "replayed", "final_digest": "replayed",
        }],
    }
    assert replayed_authored_rows(rows, receipt, "pinned") == rows[:1]
    with pytest.raises(ValueError, match="different runtime"):
        replayed_authored_rows(rows, receipt, "other")
    receipt["items"][0]["original_digest"] = "changed"
    with pytest.raises(ValueError, match="changed the original submission"):
        replayed_authored_rows(rows, receipt, "pinned")


def test_validity_retry_publishes_only_its_original_abandoned_slot(tmp_path):
    pilot = StoragePath(str(tmp_path))
    runs = pilot / "agentic"
    original = runs / "v11-fresh-ot-tblite-mistral-01/ot-tblite/101/status.json"
    existing = original.parent.parent / "102/status.json"
    retry = pilot / "reauthor/agentic-rno-v1/checked/a/status.json"
    for path, terminal in ((original, "abandoned"), (existing, "accepted"), (retry, "accepted")):
        path.write_text(json.dumps({"terminal": terminal}))
    manifest = pilot / "protocol/slot-retries/accepted-agentic-agentic-rno-v1.json"
    entry = {
        "original_status": str(original), "previous_effective_status": str(original),
        "replacement_status": str(retry), "final_digest": "accepted-retry",
    }
    manifest.write_text(json.dumps({"slots": [entry]}))
    assert dict(slot_status_paths(runs, effective_slots(runs))) == {str(original): retry, str(existing): existing}

    direct = pilot / "protocol/direct-materialization/accepted-agentic-ot-tblite.json"
    direct.write_text(json.dumps({"slots": [{**entry, "replacement_status": str(existing)}]}))
    with pytest.raises(ValueError, match="unaccepted pilot checkpoint"):
        effective_slots(runs)


def test_publication_does_not_overwrite_a_newer_accepted_slot(tmp_path, monkeypatch):
    pilot = StoragePath(str(tmp_path))
    original = pilot / "chat/v11-fresh-ifbench-deepseek-01/ifbench/1/status.json"
    original.write_text(json.dumps({"terminal": "abandoned"}))
    checked = pilot / "direct-materialization/ifbench/checked/first/status.json"
    checked.write_text(json.dumps({"terminal": "accepted"}))
    previous = {
        "original_status": str(original), "previous_effective_status": str(original),
        "replacement_status": str(checked), "final_digest": "first",
    }
    registry = pilot / "protocol/direct-materialization/accepted-chat-ifbench.json"
    receipt = pilot / "canary/receipt.json"
    indexed = {"runtime": "pinned", "receipt": str(receipt), "slots": [previous]}
    registry.write_text(json.dumps(indexed))
    receipt.write_text(json.dumps({
        "packet_sha256": FINAL_PACKET_SHA, "family": "ifbench", "runtime": "pinned",
        "items": [{"original_status": str(original), "digest": "first"}],
    }))
    concurrent = {**previous, "original_status": str(original.parent.parent / "2/status.json"), "final_digest": "second"}
    actual_write = LocalConditionalObject.write

    def commit_after_other_publisher(target, data, *, expected_version):
        assert target.path == str(registry)
        actual_write(target, json.dumps({**indexed, "slots": [previous, concurrent]}).encode(),
                     expected_version=expected_version)
        return actual_write(target, data, expected_version=expected_version)

    monkeypatch.setattr(LocalConditionalObject, "write", commit_after_other_publisher)
    with pytest.raises(ConditionalWriteError):
        direct.publish_acceptances(pilot, receipt, "pinned")
    assert json.loads(registry.read_text())["slots"] == [previous, concurrent]


@pytest.mark.parametrize(
    "value,question_wording,aliases",
    (
        ("1915", "In what year", ("1915",)),
        ("1915-03", "In what month and year", ("March 1915", "1915-03")),
        ("1915-03-04", "On what date", ("1915-03-04", "4 March 1915", "March 4, 1915")),
    ),
)
def test_simpleqa_question_matches_the_reference_precision(value, question_wording, aliases):
    seed = {
        "title": "816 Juliana",
        "property": "P575",
        "world_relation": "discovery date of a numbered minor planet",
        "reference_urls": ["https://example.org/minor-planet"],
        "answer": value,
        "same_label_candidates": 1,
        "relation_candidates": 1,
    }
    question, accepted = question_and_aliases(seed)
    assert question.startswith(question_wording)
    assert "numbered minor planet 816 Juliana" in question
    assert accepted == aliases


def test_original_task_id_with_directory_keeps_controls_next_to_the_input(tmp_path):
    task, controls = verified_instruction_task(
        "example",
        {
            "seed_id": "independent-instructions",
            "source_revision": "pinned",
            "screen": "Atlas Brook Cloud Drift Elms Flint Grove Heath Iris Juniper Knoll Lake",
            "capability_category": "count",
            "registered_constraints": ["count:count_increment_word"],
        },
    )
    task = task.model_copy(update={"id": "source/reviewed-task"})
    path = direct.stage_native_input(StoragePath(str(tmp_path)), task, controls)
    assert source_controls(str(path), task) == controls


def test_native_archive_prefers_only_a_seal_bound_to_the_original_receipt(tmp_path):
    base = StoragePath(str(tmp_path))
    old = base / "canary/receipt.json"
    sealed = old.parent / "scale-ready.json"
    payload = json.dumps({"packet_sha256": FINAL_PACKET_SHA, "items": [{"status": "accepted"}]}).encode()
    old.write_bytes(payload)
    updated = {"packet_sha256": FINAL_PACKET_SHA, "items": [{"proposal": "seed"}]}
    sealed.write_text(json.dumps({**updated, "original_receipt_sha256": sha256(payload).hexdigest()}))
    assert [path for path, _ in archived_receipts(base)] == [sealed]

    old.write_bytes(payload + b" ")
    assert [path for path, _ in archived_receipts(base)] == [old]


def test_structure_refill_rejects_a_changed_sealed_sample(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    audit = root / "p1/human-audit"
    packet = b"[]"
    (audit / "review-bundle-v11.json").write_bytes(packet)
    (audit / "review-unblinding-key-v11.json").write_text("{}")
    packet_sha = sha256(packet).hexdigest()
    monkeypatch.setattr(direct, "FINAL_PACKET_SHA", packet_sha)
    sample = root / "refill/pdbthink/sample.json"
    original = b'{"sample": [], "reserve": []}'
    sample.write_bytes(original + b" ")
    receipt = root / "refill/receipt.json"
    receipt.write_text(json.dumps({
        "packet_sha256": packet_sha,
        "sample": str(sample),
        "sample_sha256": sha256(original).hexdigest(),
    }))

    with pytest.raises(ValueError, match="does not bind the approved packet and proposals"):
        direct.structure_inputs(root, refill_receipt=receipt)


def test_screened_structural_refill_can_fill_a_failed_canary_slot(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    receipt = root / "canary/receipt.json"
    refill = root / "writer/receipt.json"
    receipt.write_text(json.dumps({
        "family": "pdbthink",
        "runtime": "pinned",
        "packet_sha256": FINAL_PACKET_SHA,
        "accepted": 1,
        "items": [
            {"original_status": "finished", "proposal": "accepted-structure", "digest": "verified"},
            {"original_status": "open", "proposal": "failed-structure", "digest": None},
        ],
    }))
    selected = {}

    def capture(_root, *, canary, exclude, used, include_primary, refill_receipt):
        selected.update(exclude=exclude, used=used, refill=refill_receipt)
        return []

    monkeypatch.setattr("p1_direct_materialization.structure_inputs", capture)
    with pytest.raises(ValueError, match="no additional qualified"):
        direct.run_materialization(
            root, root / "new-wave", "pinned", "pdbthink",
            canary_receipt=receipt, structure_refill_receipt=refill,
        )

    assert selected == {
        "exclude": {"finished"},
        "used": {"accepted-structure", "failed-structure"},
        "refill": refill,
    }
