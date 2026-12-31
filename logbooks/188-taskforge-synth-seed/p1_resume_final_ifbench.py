# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume the private P1 IFBench wave from the final reviewed versions."""

import argparse
import json
from hashlib import sha256

from p1_decon import read, write
from p1_driver import validate_prebuilt_inputs
from p1_final_packet import FINAL_RUNTIME
from p1_grader_audit import current_workpiece
from p1_round_seven import v10_task
from p1_round_six import verifier_digest
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.model.controls import CONTROLS

FAMILY = "ifbench"
FINAL_PACKET_SHA = "36b40674f31128d8aec916224182be2adbc02a0f787fcaa6b35c109867ea5d37"


def stage(root: StoragePath, output: StoragePath) -> list[dict]:
    """Stage the reviewed TaskSpecs and authored controls for normal P1 Validate."""
    audit = root / "p1/human-audit"
    payload = (audit / "review-bundle-v11.json").read_bytes()
    seal = read(audit / "review-bundle-v11-receipt.json")
    if sha256(payload).hexdigest() != FINAL_PACKET_SHA or seal["sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The resume wave requires the exact final packet")
    if seal["runtime"] != FINAL_RUNTIME:
        raise ValueError("The final packet runtime differs from the pilot pin")
    key = read(audit / "review-unblinding-key-v11.json")
    rows = [row for row in json.loads(payload) if row["family"] == FAMILY]
    if len(rows) != seal["families"][FAMILY] or not rows:
        raise ValueError("The final packet must cover the complete reviewed IFBench cohort")
    inputs = []
    for row in rows:
        identifier = row["blinded_id"]
        entry = key[identifier]
        piece = current_workpiece(entry)
        assert piece.submission is not None
        task = v10_task(piece.submission.task, FAMILY)
        summary = row["grader_summary"]
        if json.loads(task.grader.model_dump_json())["parameters"] != summary["settings"]:
            raise ValueError(f"The pilot task's verifier differs from V11 for {identifier}")
        evidence = row.get("ifbench_round_eight_replay")
        if evidence and evidence["effective_verifier_sha256"] != verifier_digest(task):
            raise ValueError(f"The issue replay used a different checker for {identifier}")
        folder = output / "inputs" / FAMILY
        path = folder / f"{identifier}{TASK_SUFFIX}"
        path.write_text(task.model_dump_json())
        (folder / f"{identifier}{CONTROLS_SUFFIX}").write_bytes(CONTROLS.dump_json(piece.submission.controls))
        inputs.append(
            {
                "input": str(path),
                "blinded_id": identifier,
                "proposal": entry["proposal"],
                "author_role": entry["author_role"],
                "reviewed_digest": entry["final_digest"],
                "solver_image": None,
            }
        )
    write(output / "input-plan.json", {"runtime": FINAL_RUNTIME, "packet_sha256": FINAL_PACKET_SHA, "inputs": inputs})
    return inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    teacher = parser.add_mutually_exclusive_group()
    teacher.add_argument("--shared-teacher-routes", nargs=2, metavar=("DEEPSEEK", "MISTRAL"))
    teacher.add_argument("--hosted-teachers", action="store_true")
    parser.add_argument("--resume-held", action="store_true")
    args = parser.parse_args()
    inputs = stage(args.root, args.output)
    print("P1_RESUME_STARTED", FAMILY, len(inputs), FINAL_RUNTIME, FINAL_PACKET_SHA, flush=True)
    routes = tuple(args.shared_teacher_routes) if args.shared_teacher_routes else None
    accepted, outcomes = validate_prebuilt_inputs(
        args.root,
        args.output,
        "v11-resume",
        FAMILY,
        inputs,
        chat_concurrency=3,
        resume_held=args.resume_held,
        hosted_teachers=args.hosted_teachers,
        shared_teacher_routes=routes,
    )
    report = {
        "runtime": FINAL_RUNTIME,
        "packet_sha256": FINAL_PACKET_SHA,
        "family": FAMILY,
        "inputs": len(inputs),
        "outcomes": dict(outcomes),
        "accepted": [entry for entry, _ in accepted],
        "shared_teacher_routes": routes,
        "hosted_teachers": args.hosted_teachers,
    }
    write(args.output / "resume-receipt.json", report)
    print("P1_RESUME_OUTCOMES", FAMILY, dict(outcomes), flush=True)


if __name__ == "__main__":
    main()
