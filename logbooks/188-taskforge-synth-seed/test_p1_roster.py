# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise digest-bound export from original and refill checkpoints."""

import json
import sys
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from p1_1405_author_publish import (
    accepted_snapshot, longbench_screen_rows, run_screen, screened_digests, stage_authored_input,
)
from p1_1425_digest_roster import accepted_record, roster_workpiece
from p1_1500_rl_export import main as export_roster
from p1_1500_rl_export import SCHEMA, project
from p1_direct_materialization import stage_native_input
from p1_grader_probes import PACKET_JUDGE_MODEL
from p1_seal_hf_archive import scrub_task_copy
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX, WORKPIECE, input_key
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.review import BandOutcome, Difficulty, ValidationResult
from taskforge.model.workpiece import Repaired, Submission, Terminal, Workpiece
from verifyit.spec import ExactSpec


@pytest.mark.parametrize("refill", [False, True])
def test_accepted_roster_projects_the_exact_checkpoint(tmp_path, monkeypatch, refill):
    pilot = tmp_path / "p1" / "fresh-v11"
    original = pilot / "chat" / "cohort" / "imo-answerbench" / "1" / "status.json"
    status = (pilot.parent / "refill-1305" / "canary" / "1" / "status.json") if refill else original
    status.parent.mkdir(parents=True)
    task = TaskSpec(
        id="competition-problem",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="What is two plus three?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec(expected=("5",))).grader,
    )
    submission = Submission(task, (), "")
    difficulty = Difficulty(0.5, BandOutcome.IN_BAND, 2)
    evidence = ValidationResult(submission.digest, (), (), (), difficulty=difficulty)
    piece = Workpiece(
        "1", Repaired(submission), submission=submission, terminal=Terminal.ACCEPTED, evidence=(evidence,),
    )
    workpiece = status.with_name("workpiece.json")
    workpiece.write_bytes(WORKPIECE.dump_json(piece))
    status.write_text(json.dumps({"terminal": "accepted", "final_digest": submission.digest}))
    replacement = {"replacement_workpiece": str(workpiece), "final_digest": submission.digest} if refill else None
    root = StoragePath(str(pilot))
    entry = accepted_record(root, "chat", str(original), StoragePath(str(status)), replacement)

    assert entry["family"] == "imo-answerbench"
    assert entry["slot"] == "chat/cohort/imo-answerbench/1/status.json"
    assert entry["workpiece"] == str(workpiece if refill else workpiece.relative_to(pilot))
    [row] = project(root, [entry])
    assert row["submission_sha256"] == submission.digest
    assert row["source_task_id"] == task.id

    pointer = root / "rl-exports/snowball-1500-canonical-receipt.json"
    pointer.write_text('{"rows":650}')
    monkeypatch.setattr("p1_1500_rl_export.TARGETS", {"chat": 1})

    def export(status, entries, *, sealed=False):
        payload = json.dumps({
            "roster_status": status,
            "release_status": "sealed" if sealed else None,
            "items": entries,
            "counts": {"chat": {"accepted": len(entries), "planned": 1}},
            "packet_sha256": "packet",
        })
        roster = root / f"{sha256(payload.encode()).hexdigest()}.json"
        roster.write_text(payload)
        mode = "--sealed" if sealed else "--require-complete"
        monkeypatch.setattr(sys, "argv", ["export", str(root), "runtime", str(roster), mode])
        export_roster()

    with pytest.raises(ValueError, match="requires a complete roster"):
        export("partial", [entry])
    with pytest.raises(ValueError, match="requires a complete roster"):
        export("complete", [])
    export("complete", [entry])

    sealed = accepted_record(root, "chat", str(original), StoragePath(str(status)), replacement, release=True)
    assert sealed["difficulty"] == {"counterpart_pass_rate": 0.5, "band": "IN_BAND", "measured_trials": 2}
    assert sealed["receipts"]["checkpoint_sha256"] == sha256(workpiece.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="full accepted release roster and evidence"):
        export("partial", [entry], sealed=True)
    export("partial", [sealed], sealed=True)

    assert pointer.read_text() == '{"rows":650}'
    [receipt] = (root / "rl-exports/*/receipt.json").glob()
    released = json.loads(receipt.read_text())
    assert released["rows"] == 1
    assert released["release_status"] == "sealed"


def test_roster_rejects_an_unrelated_checkpoint():
    pilot = StoragePath("s3://regional/taskforge/p1/fresh-v11")

    with pytest.raises(ValueError, match="P1 storage root"):
        roster_workpiece(pilot, "s3://regional/taskforge/w0/workpiece.json")


def test_archive_scrub_retains_the_exact_submission_link(tmp_path):
    contact = "example" + "@" + "example.org"
    task = TaskSpec(
        id="contact-in-fixture",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=f"Contact {contact}."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec(expected=("hello",))).grader,
    )
    spec = task.model_dump_json()
    digest = sha256(spec.encode()).hexdigest()
    path = tmp_path / "archive.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "task_spec": spec, "task_sha256": digest, "submission_sha256": "validated-digest",
    }], schema=SCHEMA), path)

    assert scrub_task_copy(path, 1) == 1

    [row] = pq.read_table(path).to_pylist()
    assert contact not in row["task_spec"]
    assert row["submission_sha256"] == "validated-digest"
    assert row["task_sha256"] == sha256(row["task_spec"].encode()).hexdigest()
    assert row["task_sha256"] != digest


def test_two_authored_tasks_with_the_same_id_keep_separate_inputs(tmp_path):
    root = StoragePath(str(tmp_path))
    task = TaskSpec(
        id="shared-id",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="What is two plus three?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec(expected=("5",))).grader,
    )
    other = task.model_copy(update={
        "context": ConversationInput(events=(TextMessage(role="user", content="What is one plus four?"),)),
    })
    submissions = [Submission(candidate, (), "") for candidate in (task, other)]
    paths = [stage_authored_input(root, submission) for submission in submissions]
    assert paths[0] != paths[1]
    assert [TaskSpec.model_validate_json(path.read_bytes()) for path in paths] == [task, other]
    assert stage_authored_input(root, submissions[0]) == paths[0]


@pytest.mark.parametrize("stage", ["prepare", "l1", "l2", "publish"])
def test_split_screen_preserves_the_accepted_digest_snapshot(tmp_path, stage):
    output = StoragePath(str(tmp_path))
    index = output / "accepted-index.json"
    accepted = [{"workpiece": "workpiece.json", "final_digest": "original"}]
    index.write_text(json.dumps(accepted))

    with pytest.raises(ValueError, match="accepted digest index"):
        replacement = [{"workpiece": "workpiece.json", "final_digest": "different"}]
        run_screen(stage, output, index, output / "references", replacement, None)

    assert json.loads(index.read_text()) == accepted


def test_longbench_early_screen_drops_an_answer_found_without_the_document(tmp_path):
    root = StoragePath(str(tmp_path))
    rows = [{"final_digest": "needs-document"}, {"final_digest": "blind-solve"}]
    for row, guesses in zip(rows, ("ABBCD", "AAAAA"), strict=True):
        digest = row["final_digest"]
        path = root / "no-document" / f"{digest}.json"
        path.write_text(json.dumps({
            "submission_sha256": digest,
            "model": PACKET_JUDGE_MODEL,
            "provider": "Together",
            "status": "graded",
            "trials": 5,
            "choices": list(guesses),
            "correct": guesses.count("A"),
        }))

    [retained] = longbench_screen_rows(root, rows, measure=False)

    assert retained["final_digest"] == "needs-document"
    assert StoragePath(retained["no_document_control"]).name == "needs-document.json"
    (root / "accepted-index.json").write_text(json.dumps([{**retained, "family": "longbench-v2"}]))
    assert screened_digests(root, "longbench-v2") == {"needs-document", "blind-solve"}


def test_partial_publication_keeps_its_snapshot_when_another_task_finishes(tmp_path, monkeypatch):
    run = StoragePath(str(tmp_path))
    index = run / "final-digest-screen-partial" / "accepted-index.json"
    first = {"workpiece": "first", "final_digest": "first-digest"}
    later = {"workpiece": "later", "final_digest": "later-digest"}
    completed = [first]
    monkeypatch.setattr("p1_1405_author_publish.authored_rows", lambda *_, **__: list(completed))

    index.write_text(json.dumps(accepted_snapshot(run, "longbench-v2", index)))
    completed.append(later)

    assert accepted_snapshot(run, "longbench-v2", index, published_digests={"first-digest"}) == [first]
    assert accepted_snapshot(run, "longbench-v2", None) == [first, later]
    fresh_index = run / "final-digest-screen-next/accepted-index.json"
    assert accepted_snapshot(run, "longbench-v2", fresh_index, published_digests={"first-digest"}) == [later]
    assert accepted_snapshot(run, "longbench-v2", fresh_index, screening_digests={"first-digest"}) == [later]
    assert accepted_snapshot(run, "longbench-v2", index, screening_digests={"first-digest"}) == [first]


def test_recovered_author_screen_keeps_only_the_requested_slot(tmp_path, monkeypatch):
    run = StoragePath(str(tmp_path))
    index = run / "final-digest-screen-recovery/accepted-index.json"
    rows = [
        {"workpiece": str(run / slot / "workpiece.json"), "final_digest": digest}
        for slot, digest in (("403", "earlier"), ("412", "recovered"))
    ]
    monkeypatch.setattr("p1_1405_author_publish.authored_rows", lambda *_, **__: rows)

    selection = accepted_snapshot(run, "longbench-v2", index, workpiece_slots=frozenset({"412"}))

    assert selection == [rows[1]]
    index.write_text(json.dumps(selection))
    assert accepted_snapshot(run, "longbench-v2", index) == selection
    with pytest.raises(ValueError, match="contains another workpiece slot"):
        accepted_snapshot(run, "longbench-v2", index, workpiece_slots=frozenset({"403"}))


def test_early_snapshot_skips_unstarted_slots_but_full_scan_requires_them(tmp_path):
    run = StoragePath(str(tmp_path))
    sample = run / "driver-inputs/author/sample.json"
    proposal = str(run / "livecodebench/409.proposal.json")
    sample.write_text(json.dumps({"sample": [{"proposal": proposal}]}))
    index = run / "final-digest-screen-partial/accepted-index.json"

    assert accepted_snapshot(run, "livecodebench", index) == []
    with pytest.raises(FileNotFoundError, match="409/workpiece.json"):
        accepted_snapshot(run, "livecodebench", None)


def test_native_coding_snapshot_binds_the_staged_task_controls_and_seed(tmp_path, monkeypatch):
    run = StoragePath(str(tmp_path))
    family = "livecodebench"
    seed_id = "native-seed-a" * 4
    task = TaskSpec(
        id=f"native-lcb-{seed_id[:24]}",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Return five."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec(expected=("5",))).grader,
    )
    control = Control(Candidate("5"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE)
    controls = (control,)
    native = stage_native_input(run / "inputs" / family, task, controls)
    sample = run / "driver-inputs/native/sample.json"
    pending = native.parent / f"pending{TASK_SUFFIX}"
    sample.write_text(json.dumps({"sample": [{"proposal": str(native)}, {"proposal": str(pending)}]}))
    submission = Submission(task, controls, "")
    workpiece = run / "native" / str(input_key(str(native))) / "workpiece.json"
    piece = Workpiece(task.id, Repaired(submission), submission=submission, terminal=Terminal.ACCEPTED)
    workpiece.write_bytes(WORKPIECE.dump_json(piece))

    writer = run / "writer" / family
    proposal = writer / "proposal.proposal.json"
    (writer / "rendered-sample.json").write_text(json.dumps([{"seed_id": seed_id, "proposal": str(proposal)}]))
    pin = {"manifest": str(run / "qualified.json"), "sha256": "manifest-digest"}
    evidence = writer / "proposal.resources/seed/evidence.json"
    payload = json.dumps({"seed_id": seed_id, "seed_qualification": pin}).encode()
    evidence.write_bytes(payload)
    monkeypatch.setattr(
        "p1_1405_author_publish.qualified_seed_rows",
        lambda _path, _family: [{"seed_id": seed_id, "seed_qualification": pin}],
    )
    index = run / "final-digest-screen-partial/accepted-index.json"

    [accepted] = accepted_snapshot(run, family, index)

    assert accepted["workpiece"] == str(workpiece)
    assert accepted["proposal"] == str(proposal)
    assert accepted["final_digest"] == submission.digest
    assert accepted["seed_sha256"] == sha256(payload).hexdigest()
    altered = native.parent / (native.name.removesuffix(TASK_SUFFIX) + CONTROLS_SUFFIX)
    altered.write_bytes(CONTROLS.dump_json(()))
    with pytest.raises(ValueError, match="staged input or controls"):
        accepted_snapshot(run, family, index)


def test_combined_snapshot_freezes_existing_digests_across_writer_runs(tmp_path, monkeypatch):
    root = StoragePath(str(tmp_path))
    first, second = root / "first", root / "second"
    index = first / "final-digest-screen-combined" / "accepted-index.json"
    a = {"workpiece": "first", "final_digest": "known"}
    b = {"workpiece": "second", "final_digest": "fresh"}
    finished = {first: [a], second: [b]}
    monkeypatch.setattr(
        "p1_1405_author_publish.authored_rows",
        lambda run, _family, *, allow_partial: list(finished[run]) if allow_partial else [],
    )
    rows = accepted_snapshot(
        first, "frontierscience-research", index, additional_runs=(second,), published_digests={"known"}
    )
    assert rows == [b]
    index.write_text(json.dumps(rows))
    finished[second].append({"workpiece": "later", "final_digest": "later"})
    assert accepted_snapshot(first, "frontierscience-research", index, additional_runs=(second,)) == [b]
