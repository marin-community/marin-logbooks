# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage qualified native tasks and validate an isolated P1 canary."""

import argparse
import json
import time
from collections import Counter
from hashlib import sha256

from p1_decon import read, write
from p1_driver import validate_prebuilt_inputs
from p1_final_packet import FINAL_RUNTIME
from p1_ifbench_direct import verified_instruction_task
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX, difficulty_receipt, input_key
from taskforge.model.controls import CONTROLS
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality_contract import IFBENCH_NAMESPACES

FAMILY = "ifbench"
WAVE = "v11-direct-ifbench-canary"
CANARY_SLOTS = 4


def available_instructions(pilot: StoragePath) -> list[tuple[dict, dict]]:
    """Read screened inputs whose current effective checkpoint is unaccepted."""
    plan = read(pilot / "protocol/screened-source-recovery.json")
    if plan["packet_sha256"] != FINAL_PACKET_SHA or plan["reviewed_runtime"] != FINAL_RUNTIME:
        raise ValueError("Screened source plan does not match V11")
    result = []
    for slot in plan["slots"]:
        if slot["family"] != FAMILY:
            continue
        status = StoragePath(slot["replacement_status"])
        if not status.exists() or read(status)["terminal"] not in {Terminal.ABANDONED, Terminal.REJECTED}:
            continue
        payload = StoragePath(slot["replacement_seed_evidence"]).read_bytes()
        if sha256(payload).hexdigest() != slot["replacement_seed_sha256"]:
            raise ValueError("The qualified IFBench input changed")
        result.append((slot, json.loads(payload)))
    return result


def instructions_canary(pilot: StoragePath) -> list[tuple[dict, dict]]:
    """Take one failed slot from each of the eight screened constraint namespaces."""
    selected = {}
    for slot, seed in available_instructions(pilot):
        selected.setdefault(seed["capability_category"], (slot, seed))
    if set(IFBENCH_NAMESPACES) - selected.keys():
        raise ValueError("The IFBench canary needs one available seed from each namespace")
    return [selected[name] for name in IFBENCH_NAMESPACES]


def require_same_task(final, original) -> None:
    """Reject a materialized acceptance if its visible prompt or grader was rewritten."""
    fields = ("context", "grader", "answer_format", "resources", "environment_requirements")
    if any(getattr(final, field) != getattr(original, field) for field in fields):
        raise ValueError("A direct acceptance changed its source-bound task")


def run_canary(root: StoragePath, output: StoragePath, runtime: str) -> None:
    """Run normal P1 controls and measure yield without touching production checkpoints."""
    start = time.monotonic()
    pilot = root / "p1/fresh-v11"
    selection = instructions_canary(pilot)
    inputs = []
    originals = {}
    identities = {}
    cohorts = {}
    for index, (slot, seed) in enumerate(selection):
        role = ("deepseek", "mistral")[index % 2]
        task, controls = verified_instruction_task(input_key(slot["replacement_proposal"]).name, seed)
        identities[task.id] = (slot, seed["capability_category"])
        cohorts.setdefault(role, len(cohorts) + 1)
        path = output / "inputs" / FAMILY / f"{task.id}{TASK_SUFFIX}"
        payload = task.model_dump_json()
        control_payload = CONTROLS.dump_json(controls)
        controls_path = path.parent / f"{task.id}{CONTROLS_SUFFIX}"
        if path.exists() and path.read_text() != payload:
            raise ValueError("Direct canary task differs from its checkpointed input")
        if controls_path.exists() and controls_path.read_bytes() != control_payload:
            raise ValueError("Direct canary controls differ from the checkpointed input")
        path.write_text(payload)
        controls_path.write_bytes(control_payload)
        proposal = slot["replacement_proposal"]
        originals[proposal] = task
        inputs.append(
            {"proposal": proposal, "input": str(path), "author_role": role, "solver_image": None}
        )
    print("P1_DIRECT_CANARY_START", FAMILY, len(inputs), flush=True)
    accepted, outcomes = validate_prebuilt_inputs(
        root, output, WAVE, FAMILY, inputs, chat_concurrency=CANARY_SLOTS, shared_phase_slots=CANARY_SLOTS
    )
    retained = {}
    for entry, final in accepted:
        original = originals[entry["proposal"]]
        require_same_task(final, original)
        retained[entry["proposal"]] = entry
    bands: Counter[str] = Counter()
    evidence = []
    for row in inputs:
        key = input_key(row["input"])
        role = row["author_role"]
        path = output / f"{WAVE}-{FAMILY}-{role}-{cohorts[role]:02d}" / str(key) / "workpiece.json"
        piece = WORKPIECE.validate_json(path.read_bytes())
        task = originals[row["proposal"]]
        slot, namespace = identities[task.id]
        exact = retained.get(row["proposal"])
        difficulty = difficulty_receipt(piece.difficulty)
        if exact:
            if difficulty is None:
                raise ValueError("Every accepted direct task needs measured counterpart trials")
            bands[difficulty["band"]] += 1
        evidence.append(
            {
                "key": slot["key"],
                "namespace": namespace,
                "prior_status": slot["replacement_status"],
                "seed_sha256": slot["replacement_seed_sha256"],
                "input": row["input"],
                "workpiece": str(path),
                "terminal": str(piece.terminal),
                "difficulty": difficulty,
                "digest": exact["final_digest"] if exact else None,
            }
        )
    summary = {
        "family": FAMILY, "packet_sha256": FINAL_PACKET_SHA, "runtime": runtime,
        "attempted": len(selection), "accepted": len(retained), "outcomes": dict(outcomes),
        "bands": dict(bands), "seconds": round(time.monotonic() - start, 2),
    }
    write(output / "receipt.json", {**summary, "items": evidence})
    print("P1_DIRECT_CANARY", json.dumps(summary, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--runtime", required=True)
    args = parser.parse_args()
    if not str(args.output).startswith(str(args.root / "p1/fresh-v11/direct-materialization") + "/"):
        parser.error("The direct canary must write to its isolated pilot prefix")
    run_canary(args.root, args.output, args.runtime)


if __name__ == "__main__":
    main()
