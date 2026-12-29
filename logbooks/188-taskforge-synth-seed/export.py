# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write an accepted Taskforge cohort for the existing Atlas TaskSpec converter."""

import argparse
import json
from collections.abc import Iterator, Set
from hashlib import sha256
from itertools import batched

import pyarrow as pa
import pyarrow.parquet as pq
from overlap import FIRST_PARTY_LICENSE, repair_license, repair_overlap
from p1_quality import (
    VERIFYIT_MODES,
    WITHIN_FAMILY_FAMILIES,
    choice_findings,
    prompt_findings,
    quality_profile,
    verify_export_entries,
)
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading import answer_submission
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    ConversationTrace,
    GradingAttempt,
    SubmissionFailure,
    TaskSpec,
    TextMessage,
    TextSubmission,
)
from taskcompendium.pipeline.verification import answer_event
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskforge.model.content_hash import digest
from taskforge.model.controls import ControlKind
from taskforge.model.workpiece import WORKPIECE, Terminal, Workpiece
from taskforge.stages.quality_contract import grader_contract_findings
from taskforge.stages.rules import passed

from experiments.post_training.task_curation.datasets.taskforge import (
    ORACLE_ANSWER_FILE,
    ORACLE_SOLVE_SCRIPT,
    bind_hosted_judge,
)
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN

COUNTERPARTS = ("author", "solver", "adversary", "solve_review", "validation_judge", "qc_review", "rl_judge")
ADMITTED_L2 = {"INDEPENDENT"}
RELEASE_BATCH_ROWS = 64
RELEASE_SCHEMA = pa.schema(
    [
        (TASK_SPEC_COLUMN, pa.string()),
        ("family", pa.string()),
        ("benchmark", pa.string()),
        ("mode", pa.string()),
        ("roles_json", pa.string()),
        ("upstream_json", pa.string()),
        ("l2_verdict", pa.string()),
        ("license", pa.string()),
        ("ngram13_overlap", pa.float64()),
        ("ngram13_overlap_prompt", pa.float64()),
        ("counterpart_pass_rate", pa.float64()),
        ("difficulty_band", pa.string()),
        ("difficulty_trials", pa.int64()),
        ("solver_passes", pa.list_(pa.bool_())),
        ("controls_json", pa.string()),
        ("adversary_json", pa.string()),
        ("review_json", pa.string()),
        ("workpiece", pa.string()),
    ]
)


def with_oracle_answer(workpiece: Workpiece, entry: dict) -> TaskSpec:
    """Retain an authored canonical reply only if the final grader validated it."""
    submission = workpiece.submission
    assert submission is not None
    task = submission.task
    if task.answer_type not in CONVERSATION_ANSWERS or any(
        resource.path == ORACLE_SOLVE_SCRIPT for resource in (*task.resources.all, *task.resources.oracle)
    ):
        return task
    canonical = next((item for item in task.resources.oracle if item.path == ORACLE_ANSWER_FILE), None)
    if canonical is None:
        return task
    reply = resource_bytes(canonical).decode(errors="replace").strip()
    # A verifier may accept an alternate probe. The oracle is the author's designated reply.
    selected = next(
        (
            (evidence_index, position, result)
            for evidence_index, evidence in reversed(tuple(enumerate(workpiece.evidence)))
            if evidence.task_digest == submission.digest
            for position, result in enumerate(evidence.controls)
            if result.met
            and result.cause is None
            and result.grade is not None
            and result.grade.status is Outcome.GRADED
            and passed(result.grade)
            and (control := submission.controls[result.index]).kind is ControlKind.POSITIVE
            and not control.candidate.files
            and control.candidate.reply.strip() == reply
        ),
        None,
    )
    stored = None
    if selected is not None and reply:
        attempt = GradingAttempt(
            ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=reply)))
        )
        try:
            answer = answer_submission(task, attempt)
        except SubmissionFailure:
            pass
        else:
            representations = (reply, answer.value) if isinstance(answer, TextSubmission) else (reply,)
            for value in representations:
                replay = GradingAttempt(ConversationTrace(events=(*task.context.events, answer_event(task, value))))
                try:
                    reproduced = answer_submission(task, replay)
                except SubmissionFailure:
                    continue
                if reproduced == answer:
                    stored = value
                    break
    oracle = tuple(item for item in task.resources.oracle if item.path != ORACLE_ANSWER_FILE)
    labels = dict(task.labels)
    labels.pop("taskforge.oracle_provenance", None)
    if stored is None:
        labels["oracle_absent"] = "true"
        labels["taskforge.oracle_omission_reason"] = "unverified_canonical_reply"
    else:
        assert selected is not None
        evidence_index, position, result = selected
        assert result.grade is not None
        oracle += (inline_resource(ORACLE_ANSWER_FILE, stored.encode()),)
        provenance = {
            "submission_digest": submission.digest,
            "control_run_id": f"{entry['workpiece']}#/evidence/{evidence_index}/controls/{position}",
            "control_index": result.index,
            "control_reply_sha256": sha256(submission.controls[result.index].candidate.reply.encode()).hexdigest(),
            "oracle_answer_sha256": sha256(stored.encode()).hexdigest(),
            "grader_digest": digest((task.grader, task.resources.verifier)),
            "teacher": entry["roles"]["author"],
            "validation_judge": entry["roles"]["validation_judge"],
            "reward": result.grade.reward,
            "selection": "authored canonical reply with matching final positive control",
        }
        labels["taskforge.oracle_provenance"] = json.dumps(provenance, sort_keys=True)
    resources = task.resources.model_copy(update={"oracle": oracle})
    return task.model_copy(update={"resources": resources, "labels": labels})


def record(entry: dict, *, promote_oracle: bool = False) -> dict:
    workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_text())
    if workpiece.terminal != Terminal.ACCEPTED or workpiece.submission is None:
        raise ValueError(f"Taskforge did not accept {workpiece.id}")
    submission = workpiece.submission
    evidence = [item for item in workpiece.evidence if item.task_digest == submission.digest]
    if not evidence or not evidence[-1].controls or not all(control.met for control in evidence[-1].controls):
        raise ValueError(f"Missing passing control evidence for {workpiece.id}")
    family = entry["family"]
    if findings := grader_contract_findings(
        submission.task, quality_profile(family), enforce_scripts=True, verifyit_modes=VERIFYIT_MODES[family]
    ):
        raise ValueError(f"Export contains an invalid grader contract: {findings}")
    if family in WITHIN_FAMILY_FAMILIES:
        location = entry.get("within_family_receipt")
        if not location:
            raise ValueError("Export requires a digest-bound within-family screen")
        verify_export_entries([entry], json.loads(StoragePath(location).read_bytes()))
    if entry["l2_verdict"] not in ADMITTED_L2:
        raise ValueError(f"Missing independent L2 verdict for {workpiece.id}")
    roles = entry["roles"]
    if any(not roles[role]["revision"] for role in COUNTERPARTS):
        raise ValueError(f"Every role needs an immutable model revision for {workpiece.id}")
    author = roles["author"]["model"]
    counterpart = roles["solver"]["model"]
    if (
        not author
        or not counterpart
        or author == counterpart
        or any(roles[role]["model"] != counterpart for role in COUNTERPARTS[1:])
    ):
        raise ValueError(f"Roles violate the counterpart rule for {workpiece.id}")
    if entry["mode"] not in {"synth", "repair"}:
        raise ValueError(f"Unknown Taskforge release mode: {entry['mode']}")
    overlap_full = overlap_prompt = None
    license_id = FIRST_PARTY_LICENSE
    upstream = entry.get("upstream")
    if entry["mode"] == "repair":
        original = TaskSpec.model_validate_json(StoragePath(entry["original"]).read_text())
        overlap = repair_overlap(original, submission.task, frozenset(entry["repo_paths"]))
        overlap_full, overlap_prompt = overlap.full, overlap.prompt
        license_id = repair_license(upstream["license"], upstream["restricted"], overlap)
    persisted = WORKPIECE.dump_python(workpiece, mode="json")
    rounds = [item for item in persisted["evidence"] if item["task_digest"] == submission.digest]
    task = with_oracle_answer(workpiece, entry) if promote_oracle else submission.task
    if entry.get("repair_protocol") == "DIRECTIVE-1432":
        if findings := prompt_findings(task, entry["family"]):
            raise ValueError(f"Export contains a solver-facing cue or restriction in {workpiece.id}: {findings}")
        if proposal := entry.get("proposal"):
            seed = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
            if seed.exists() and (findings := choice_findings(task, json.loads(seed.read_bytes()))):
                raise ValueError(f"Export contains a multiple-choice defect in {workpiece.id}: {findings}")
    difficulty = workpiece.difficulty
    if difficulty is not None:
        labels = {
            **task.labels,
            "taskforge.counterpart_pass_rate": str(difficulty.counterpart_pass_rate),
            "taskforge.difficulty_band": difficulty.band.name,
            "taskforge.difficulty_trials": str(difficulty.measured_trials),
        }
        task = task.model_copy(update={"labels": labels})
    task, hosted_model = bind_hosted_judge(task, author, counterpart)
    if hosted_model is not None:
        roles["rl_judge"]["endpoint_model"] = hosted_model
    return {
        TASK_SPEC_COLUMN: task.model_dump_json(),
        "family": entry["family"],
        "benchmark": entry["benchmark"],
        "mode": entry["mode"],
        "roles_json": json.dumps(roles, sort_keys=True),
        "upstream_json": json.dumps(upstream, sort_keys=True) if upstream else None,
        "l2_verdict": entry["l2_verdict"],
        "license": license_id,
        "ngram13_overlap": overlap_full,
        "ngram13_overlap_prompt": overlap_prompt,
        "counterpart_pass_rate": difficulty.counterpart_pass_rate if difficulty is not None else None,
        "difficulty_band": difficulty.band.name if difficulty is not None else None,
        "difficulty_trials": difficulty.measured_trials if difficulty is not None else None,
        "solver_passes": [
            trial.cause is None and trial.grade is not None and passed(trial.grade)
            for result in evidence
            for trial in result.solver
        ],
        "controls_json": json.dumps([item["controls"] for item in rounds], sort_keys=True),
        "adversary_json": json.dumps([item["adversary"] for item in rounds], sort_keys=True),
        "review_json": json.dumps(persisted["decisions"], sort_keys=True),
        "workpiece": entry["workpiece"],
    }


def records(index: str, *, promote_oracle: bool = False, only: Set[str] | None = None) -> Iterator[dict]:
    cohort: tuple[str, ...] | None = None
    with StoragePath(index).open("r") as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            if only is not None and entry["workpiece"] not in only:
                continue
            author = entry["roles"]["author"]
            key = (entry["family"], entry["benchmark"], entry["mode"], author["model"], author["revision"])
            if cohort is None:
                cohort = key
            elif key != cohort:
                raise ValueError("One release must share family, benchmark, mode, and author model pin")
            yield record(entry, promote_oracle=promote_oracle)


def write_release(index: str, output: str, *, promote_oracle: bool = False) -> int:
    """Write validated TaskSpec rows and their evidence to one cohort Parquet."""
    return write_release_rows(records(index, promote_oracle=promote_oracle), output)


def write_release_rows(rows: Iterator[dict], output: str) -> int:
    """Write serialized TaskSpec rows with the release schema."""
    path = StoragePath(output)
    if path.exists():
        raise ValueError(f"Release already exists: {output}")
    if path.parent.key:
        path.parent.mkdirs()
    count = 0
    with atomic_rename(output) as temporary:
        with (
            StoragePath(temporary).open("wb") as stream,
            pq.ParquetWriter(stream, RELEASE_SCHEMA, compression="zstd") as writer,
        ):
            for batch in batched(rows, RELEASE_BATCH_ROWS):
                writer.write_table(pa.Table.from_pylist(batch, schema=RELEASE_SCHEMA))
                count += len(batch)
        if not count:
            raise ValueError(f"Release contains no rows: {output}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="JSONL index of accepted workpieces and their provenance")
    parser.add_argument("--output", required=True)
    parser.add_argument("--promote-oracle", action="store_true", help="Promote a verified passing control reply")
    args = parser.parse_args()
    print(write_release(args.index, args.output, promote_oracle=args.promote_oracle))


if __name__ == "__main__":
    main()
