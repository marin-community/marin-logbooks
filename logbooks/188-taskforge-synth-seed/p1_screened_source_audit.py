# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Quarantine P1 acceptances that cannot be traced to their screened source."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_mrcr import verified_recall_task
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import VerifyitGrader, verifyit_spec
from taskforge.driver import input_key
from taskforge.model.quality import QualityProfile
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality_contract import IFBENCH_NAMESPACES, grader_contract_findings
from verifyit.modes.ifeval import CONSTRAINTS
from verifyit.spec import IfevalSpec

FAMILIES = ("ifbench", "mrcr")
WAVE = "v11-fresh"


def finding(family, source, task):
    if family == "ifbench":
        if source is None:
            return "missing_assigned_namespace_evidence"
        namespace = source.get("capability_category")
        names = source.get("registered_constraints")
        if namespace not in IFBENCH_NAMESPACES or not isinstance(names, list):
            return "invalid_assigned_namespace_evidence"
        assigned = {
            name
            for name in names
            if isinstance(name, str) and name.partition(":")[0] == namespace and name in CONSTRAINTS
        }
        if not assigned:
            return "invalid_assigned_namespace_evidence"
        if task is None:
            return None
        if task.labels.get("capability_category") != namespace:
            return "assigned_namespace_changed"
        if not isinstance(task.grader, VerifyitGrader):
            return "ifbench_task_contract"
        spec = verifyit_spec(task.grader)
        if not isinstance(spec, IfevalSpec) or not any(
            constraint.name in assigned for constraint in spec.constraints
        ):
            return "missing_assigned_constraint"
        if grader_contract_findings(task, QualityProfile.IFBENCH, verifyit_modes=("ifeval",)):
            return "ifbench_task_contract"
    else:
        if source is None or not {"transcript", "transcript_sha256", "answer", "nonce"} <= source.keys():
            return "missing_screened_transcript_fields"
        try:
            verified, _ = verified_recall_task("source-audit", source)
        except (KeyError, TypeError, ValueError):
            return "invalid_screened_transcript"
        if task is not None and (
            task.context != verified.context
            or task.answer_format != verified.answer_format
            or task.grader != verified.grader
        ):
            return "screened_transcript_or_grader_changed"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    phase = args.root / "p1/fresh-v11/chat"
    index = args.root / "p1/driver-inputs/chat"
    entries = []
    counters = {family: Counter() for family in FAMILIES}
    by_band = {family: Counter() for family in FAMILIES}
    for family in FAMILIES:
        for manifest in (index / f"{WAVE}-{family}-*/sample.json").glob():
            cohort = manifest.parent.name
            for row in json.loads(manifest.read_text())["sample"]:
                uri = row["proposal"]
                key = input_key(uri)
                base = phase / cohort / str(key)
                source = StoragePath(uri.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
                payload = source.read_bytes() if source.exists() else None
                evidence = json.loads(payload) if payload is not None else None
                status = base / "workpiece.json"
                piece = WORKPIECE.validate_json(status.read_bytes()) if status.exists() else None
                terminal = piece.terminal if piece is not None else None
                accepted = terminal is Terminal.ACCEPTED
                if accepted and piece.submission is None:
                    raise ValueError(f"Accepted slot has no submission: {key}")
                submission = piece.submission if accepted else None
                reason = finding(family, evidence, submission.task if submission is not None else None)
                counters[family]["planned"] += 1
                counters[family][str(terminal or "pending")] += 1
                if reason is not None:
                    counters[family]["slots_needing_screened_input"] += 1
                    if accepted:
                        band = piece.difficulty.band.name if piece.difficulty is not None else "UNMEASURED"
                        counters[family]["accepted_quarantined"] += 1
                        by_band[family][band] += 1
                    entries.append(
                        {
                            "family": family,
                            "key": str(key),
                            "proposal": uri,
                            "cohort": cohort,
                            "original_terminal": str(terminal) if terminal is not None else None,
                            "original_workpiece": str(status),
                            "original_status": str(base / "status.json"),
                            "original_accepted_digest": submission.digest if submission else None,
                            "seed_evidence_sha256": sha256(payload).hexdigest() if payload is not None else None,
                            "reason": reason,
                        }
                    )
                elif accepted:
                    counters[family]["accepted_verified"] += 1
    if any(counts["planned"] != 50 for counts in counters.values()):
        raise ValueError("Expected 50 scheduled slots for each audited family")
    receipt = {"wave": WAVE, "families": counters, "quarantined_bands": by_band, "slots": entries}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print("P1_SCREENED_AUDIT", json.dumps({"families": counters, "quarantined_bands": by_band}), flush=True)


if __name__ == "__main__":
    main()
