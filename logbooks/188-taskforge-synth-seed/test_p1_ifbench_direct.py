# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import defaultdict, deque

import pytest
from allowlist import Source
from marin.datakit.decon_keys import text_stream
from p1_direct_materialization import DirectInput, run_materialization
from p1_ifbench_direct import native_reply, verified_instruction_task
from p1_refill_ifbench_archive import available_slots, select_inputs
from p1_refill_ifbench_intake import draw_rows
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import verifyit_spec
from taskforge.model.quality import QualityProfile
from taskforge.stages.quality import visible_checks, visible_text
from taskforge.stages.quality_contract import IFBENCH_NAMESPACES
from verifyit.candidate import grade_candidate

SEED = {
    "seed_id": "independent-instructions",
    "source_revision": "pinned-source",
    "screen": "Atlas Brook Cloud Drift Elms Flint Grove Heath Iris Juniper Knoll Lake Meadow Night",
}


@pytest.mark.parametrize("namespace", IFBENCH_NAMESPACES)
def test_materialized_instruction_checks_reference_and_independent_negative(namespace):
    words = ("atlas", "brook", "cloud", "drift", "elms", "flint", "grove", "heath")
    assigned = native_reply(namespace, words)[3].name
    source = {**SEED, "capability_category": namespace, "registered_constraints": [assigned]}
    task, controls = verified_instruction_task("example", source)
    spec = verifyit_spec(task.grader)
    assert [grade_candidate(spec, control.candidate.reply, {}).reward for control in controls] == [1.0, 0.0]
    assert not any(
        result.findings
        for result in visible_checks(task, visible_text(task), document_only=False, profile=QualityProfile.IFBENCH)
    )


def test_materialization_rejects_a_seed_without_the_checker_it_needs():
    source = {**SEED, "capability_category": "count", "registered_constraints": ["count:count_unique"]}
    with pytest.raises(ValueError, match="does not permit"):
        verified_instruction_task("example", source)


def test_archive_refill_uses_new_sources_in_the_slots_assigned_namespace(tmp_path):
    qualification = {"manifest": "screened-reserve.json", "sha256": "pinned"}
    proposals = []
    for name, namespace, checker in (
        ("attempted", "count", "count:count_increment_word"),
        ("fresh", "count", "count:count_increment_word"),
        ("other", "copy", "copy:copying_multiple"),
    ):
        evidence = tmp_path / f"{name}.resources" / "seed" / "evidence.json"
        evidence.parent.mkdir(parents=True)
        evidence.write_text(json.dumps({
            **SEED,
            "seed_id": name,
            "seed_qualification": qualification,
            "capability_category": namespace,
            "registered_constraints": [checker],
        }))
        proposals.append({
            "proposal": str(tmp_path / f"{name}.proposal.json"),
            "seed_qualification": qualification,
            "capability_category": namespace,
        })
    count_slot = {"key": "count/new", "original_status": "count/original", "replacement_status": "count/screened"}
    slots = defaultdict(deque, {"count": deque([count_slot])})
    prior = {"items": [{"proposal": proposals[0]["proposal"]}]}

    [refill] = select_inputs(proposals, slots, prior, scale=True)

    assert refill.proposal == proposals[1]["proposal"]
    assert refill.original_status == count_slot["original_status"]
    assert refill.stratum == "count"
    assert refill.task.labels["capability_category"] == "count"


def test_new_archive_draw_excludes_used_prompts_and_keeps_source_terms(monkeypatch):
    uri = "s3://marin-us-east-02a/atlas/example.parquet"
    source = Source("atlas-example", "Available", False, "train", uri, "checksum", "open", "revision", 20)
    metadata = {
        "source_id": source.id, "source_uri": uri, "source_url": "https://example.test/document",
        "source_revision": "original-source-revision", "license": "cc-by-4.0",
        "license_receipt": "https://example.test/license", "category": "instruction",
    }
    repeated = "Review the draft instructions and describe how the meeting should proceed after the short opening presentation."
    fresh = "Convert the notes from this community garden bulletin into a concise announcement giving three concrete planting reminders."
    rows = [
        {"id": key, "context": {"events": [{"role": "user", "content": text}]}}
        for key, text in (("same-text", repeated.upper()), ("fresh", fresh), ("second-copy", fresh))
    ]
    monkeypatch.setattr("p1_refill_ifbench_intake.task_rows", lambda _: iter(rows))

    [selected] = draw_rows(source, metadata, set(), {text_stream(repeated)}, [])

    assert selected["task_id"] == "fresh"
    assert selected["source_revision"] == metadata["source_revision"]
    assert selected["atlas_dataset_revision"] == source.dataset_revision
    assert selected["atlas_snapshot_sha256"] == source.final_tasks_sha256
    assert selected["license_receipt"] == metadata["license_receipt"]


def test_ifbench_scale_retries_failed_canary_slots_without_replacing_accepts(monkeypatch, tmp_path):
    pilot = tmp_path / "pilot"
    original = ("held", "accepted-in-canary", "accepted-in-index")
    slots = [{"original_status": key, "replacement_status": f"{key}/screened"} for key in original]
    tracked = {slot["original_status"]: dict(slot) for slot in slots}
    tracked["accepted-in-index"]["replacement_status"] = "accepted-in-index/published"
    monkeypatch.setattr("p1_refill_ifbench_archive.effective_slots", lambda _: tracked)
    monkeypatch.setattr(
        "p1_refill_ifbench_archive.available_instructions",
        lambda _: [(slot, {"capability_category": "count"}) for slot in slots],
    )
    prior = {"items": [
        {"original_status": "held", "digest": None},
        {"original_status": "accepted-in-canary", "digest": "verified"},
    ]}

    assert list(available_slots(pilot, prior)["count"]) == [slots[0]]


@pytest.mark.parametrize("family", ["ifbench", "arc-agi-2"])
def test_materialization_dispatches_only_the_fresh_retry(monkeypatch, tmp_path, family):
    pilot = StoragePath(str(tmp_path))
    canary = pilot / "canary.json"
    canary.write_text(json.dumps({
        "family": family,
        "runtime": "same-runtime",
        "packet_sha256": FINAL_PACKET_SHA,
        "accepted": 1,
        "items": [
            {"original_status": "held", "proposal": "attempted", "digest": None},
            {"original_status": "retained", "proposal": "old-accept", "digest": "verified"},
        ],
    }))
    task, controls = verified_instruction_task("fresh", {
        **SEED, "capability_category": "count", "registered_constraints": ["count:count_increment_word"],
    })
    refills = tuple(
        DirectInput(slot, slot, proposal, "prior", "qualified-seed.json", "sha", "count", task, controls)
        for slot, proposal in (("held", "attempted"), ("held", "fresh"), ("retained", "other"))
    )
    monkeypatch.setattr("p1_direct_materialization.stage_native_input", lambda *args: "staged-input")

    def validate(root, output, wave, family, inputs, **kwargs):
        assert [row["proposal"] for row in inputs] == ["fresh"]
        raise RuntimeError("reached validator with one fresh input")

    monkeypatch.setattr("p1_direct_materialization.validate_prebuilt_inputs", validate)
    with pytest.raises(RuntimeError, match="reached validator with one fresh input"):
        run_materialization(
            pilot, pilot / "scale", "same-runtime", family, canary_receipt=canary, refill_inputs=refills,
        )
