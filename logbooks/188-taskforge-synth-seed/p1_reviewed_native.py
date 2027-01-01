# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read seed-bound native task inputs from the clean V11 packet for fresh validation."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256

from p1_decon import read
from p1_grader_audit import current_workpiece
from p1_quality import pilot_verifyit_modes
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_round_seven import v10_task
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.runtime.resources import resource_bytes
from taskforge.model.controls import Control, ControlKind
from taskforge.model.workpiece import Terminal
from verifyit.spec import Mode, spec_from_table


@dataclass(frozen=True)
class ReviewedNative:
    family: str
    proposal: str
    evidence: StoragePath
    evidence_sha256: str
    reviewed_digest: str
    task: TaskSpec
    controls: tuple[Control, ...]


def solver_identity(task: TaskSpec) -> str:
    """Identify the exact solver context and files independently of checkpoint IDs."""
    contents = [(item.path, sha256(resource_bytes(item)).hexdigest()) for item in (*task.resources.all, *task.resources.worker)]
    payload = [task.context.model_dump(mode="json"), sorted(contents)]
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reviewed_native_tasks(
    root: StoragePath, family: str, *, diagnostics: Counter[str] | None = None
) -> Iterator[ReviewedNative]:
    """Yield only independent reviewed tasks whose qualified source and verifier rebuild exactly."""
    audit = root / "p1/human-audit"
    raw = (audit / "review-bundle-v11.json").read_bytes()
    if sha256(raw).hexdigest() != FINAL_PACKET_SHA:
        raise ValueError("Native source replay requires the exact V11 packet")
    index = read(audit / "review-unblinding-key-v11.json")
    manifests = {}
    counts = diagnostics if diagnostics is not None else Counter()
    for row in json.loads(raw):
        if row["family"] != family:
            continue
        if row["holdout_receipt"]["l2_verdict"] != "INDEPENDENT":
            counts["holdout"] += 1
            continue
        entry = index[row["blinded_id"]]
        if row["control_receipt"]["submission_sha256"] != entry["final_digest"]:
            raise ValueError("Reviewed controls do not identify the pinned submission")
        proposal = entry["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        if not evidence.exists():
            counts["missing_seed_evidence"] += 1
            continue
        data = evidence.read_bytes()
        seed = json.loads(data)
        qualification = seed.get("seed_qualification")
        if not qualification or not seed.get("seed_id"):
            counts["missing_source_pin"] += 1
            continue
        manifest = qualification["manifest"]
        if manifest not in manifests:
            candidates = qualified_seed_rows(StoragePath(manifest), family)
            manifests[manifest] = {candidate["seed_id"]: candidate["seed_qualification"] for candidate in candidates}
        if manifests[manifest].get(seed["seed_id"]) != qualification:
            raise ValueError("A reviewed native task differs from its qualified input pin")
        piece = current_workpiece(entry)
        submission = piece.submission
        if piece.terminal is not Terminal.ACCEPTED or submission is None:
            counts["unaccepted_review_source"] += 1
            continue
        task = v10_task(submission.task, family)
        if not isinstance(task.grader, VerifyitGrader) or task.grader.mode == Mode.SCRIPT:
            counts["not_native"] += 1
            continue
        if task.grader.mode not in pilot_verifyit_modes(family, task.environment_requirements.docker_image):
            counts["family_mode"] += 1
            continue
        settings = row["grader_summary"]
        if spec_from_table({"mode": settings["checker"], **settings["settings"]}) != verifyit_spec(task.grader):
            counts["grader_spec_differs"] += 1
            continue
        kinds = {control.kind for control in submission.controls}
        if not {ControlKind.POSITIVE, ControlKind.NEGATIVE} <= kinds:
            counts["missing_controls"] += 1
            continue
        counts["eligible"] += 1
        yield ReviewedNative(
            family, proposal, evidence, sha256(data).hexdigest(), entry["final_digest"], task, submission.controls
        )
