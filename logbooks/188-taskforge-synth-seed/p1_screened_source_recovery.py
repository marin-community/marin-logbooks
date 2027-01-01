# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-run the two P1 families whose original proposals missed the screened sources."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive
from p1_decon import read, write
from p1_final_packet import FINAL_RUNTIME
from p1_grader_probes import packet_judge_pin
from p1_mrcr import verified_recall_task
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_source_audit import FAMILIES, finding
from p1_seeds import family_quality_inputs
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX, difficulty_receipt, input_key
from taskforge.model.controls import CONTROLS
from taskforge.model.workpiece import WORKPIECE, Terminal

WAVE = "v11-screened"
FRESH = "p1/fresh-v11"
PROTOCOL = "protocol/screened-source-recovery.json"


def screened_manifest(root: StoragePath, family: str, packet: list[dict], key: dict) -> tuple[StoragePath, list[dict]]:
    """Locate the full screened manifest that supplied the reviewed family."""
    published = {key[row["blinded_id"]]["proposal"] for row in packet if row["family"] == family}
    parents = {str(StoragePath(uri).parent) for uri in published}
    if len(parents) != 1:
        raise ValueError(f"The reviewed {family} proposals need one screened manifest")
    manifest = StoragePath(next(iter(parents))) / "sample.json"
    if not str(manifest).startswith(str(root / "p1") + "/"):
        raise ValueError("Screened proposal manifest must be in the pinned pilot")
    rows = read(manifest)["sample"]
    admitted = {row["proposal"] for row in rows}
    if len(rows) != 50 or len(admitted) != 50 or not published <= admitted:
        raise ValueError(f"{family} screened manifest does not cover its reviewed proposals")
    return manifest, rows


def stage(root: StoragePath, runtime: str, *, write_inputs: bool):
    """Bind each original pilot slot to an exact screened source and fresh output."""
    pilot = root / FRESH
    quarantine = read(pilot / "protocol/screened-source-quarantine.json")
    audit = root / "p1/human-audit"
    payload = (audit / "review-bundle-v11.json").read_bytes()
    seal = read(audit / "review-bundle-v11-receipt.json")
    if sha256(payload).hexdigest() != FINAL_PACKET_SHA or seal["sha256"] != FINAL_PACKET_SHA or seal["runtime"] != FINAL_RUNTIME:
        raise ValueError("Screened recovery must match the reviewed V11 pin")
    packet = json.loads(payload)
    key = read(audit / "review-unblinding-key-v11.json")
    output = pilot / "screened-source-recovery"
    cohorts = defaultdict(list)
    slots = []
    manifests = {}
    for family in FAMILIES:
        manifest, rows = screened_manifest(root, family, packet, key)
        family_quality_inputs(family, rows)
        manifests[family] = {"uri": str(manifest), "sha256": sha256(manifest.read_bytes()).hexdigest()}
        originals = sorted(
            (slot for slot in quarantine["slots"] if slot["family"] == family), key=lambda slot: slot["key"]
        )
        if len(originals) != len(rows):
            raise ValueError(f"Expected complete {family} quarantine for this recovery")
        for index, (original, row) in enumerate(zip(originals, rows, strict=True)):
            proposal = row["proposal"]
            source = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
            evidence_payload = source.read_bytes()
            evidence = json.loads(evidence_payload)
            if reason := finding(family, evidence, None):
                raise ValueError(f"{family} screened source failed its contract: {reason}")
            uri = proposal
            if family == "mrcr":
                identity = input_key(proposal).name
                task, controls = verified_recall_task(identity, evidence)
                staged = output / "inputs" / family
                uri = str(staged / f"{identity}{TASK_SUFFIX}")
                if write_inputs:
                    StoragePath(uri).write_text(task.model_dump_json())
                    (staged / f"{identity}{CONTROLS_SUFFIX}").write_bytes(CONTROLS.dump_json(controls))
            role = "deepseek" if index % 2 == 0 else "mistral"
            group = (family, role, None)
            cohorts[group].append(uri)
            cohort_index = list(cohorts).index(group) + 1
            raw = output / f"{WAVE}-{family}-{role}-{cohort_index:02d}" / str(input_key(uri))
            checked = output / "checked" / original["key"] / "status.json"
            slots.append(
                {
                    **original,
                    "replacement_proposal": proposal,
                    "replacement_workpiece": str(raw / "workpiece.json"),
                    "replacement_event_log": str(raw / "events.jsonl"),
                    "replacement_status": str(checked),
                    "replacement_seed_evidence": str(source),
                    "replacement_seed_sha256": sha256(evidence_payload).hexdigest(),
                }
            )
    plan = {
        "packet_sha256": FINAL_PACKET_SHA,
        "reviewed_runtime": FINAL_RUNTIME,
        "runtime_in_use": runtime,
        "judge": packet_judge_pin(),
        "source_manifests": manifests,
        "slots": slots,
    }
    return cohorts, output, plan


def publish_checked_outputs(slots: list[dict]) -> Counter[str]:
    """Publish only verified, source-bound replacements for the reported slots."""
    counts = Counter()
    for row in slots:
        output = StoragePath(row["replacement_status"])
        if output.exists():
            terminal = read(output)["terminal"]
            counts[terminal] += 1
            if terminal != Terminal.HELD:
                continue
            counts[terminal] -= 1
        workpiece = StoragePath(row["replacement_workpiece"])
        if not workpiece.exists():
            continue
        piece = WORKPIECE.validate_json(workpiece.read_bytes())
        if piece.terminal is None:
            continue
        terminal = piece.terminal
        reason = None
        if terminal is Terminal.ACCEPTED:
            if piece.submission is None:
                raise ValueError("Accepted replacement has no final submission")
            payload = StoragePath(row["replacement_seed_evidence"]).read_bytes()
            if sha256(payload).hexdigest() != row["replacement_seed_sha256"]:
                raise ValueError("Exact screened source changed during recovery")
            reason = finding(row["family"], json.loads(payload), piece.submission.task)
            if reason is not None:
                terminal = Terminal.HELD
        write(
            output,
            {
                "terminal": terminal.value,
                "difficulty": difficulty_receipt(piece.difficulty),
                "final_digest": piece.submission.digest if piece.submission else None,
                "source_finding": reason,
            },
        )
        counts[terminal.value] += 1
    return counts


def pin_recovery(manifest: StoragePath, output: StoragePath, plan: dict, *, resume: bool) -> None:
    """Keep the original source-to-slot mapping when applying a runtime fix."""
    runtime = plan["runtime_in_use"]
    if manifest.exists():
        existing = read(manifest)
        original_runtime = existing.pop("runtime_in_use")
        if existing != {key: value for key, value in plan.items() if key != "runtime_in_use"}:
            raise ValueError("Cannot change a screened replacement slot after staging")
        if runtime != original_runtime:
            if not resume:
                raise ValueError("Runtime recovery requires the original screened checkpoints")
            write(
                output / "runtime-recovery" / f"{runtime}.json",
                {
                    "packet_sha256": FINAL_PACKET_SHA,
                    "initial_runtime": original_runtime,
                    "runtime_in_use": runtime,
                    "slot_plan": str(manifest),
                },
            )
    else:
        write(manifest, plan)


async def run(
    root: StoragePath, runtime: str, *, prepare: bool, resume: bool, share_phase_permits: bool = False
):
    if share_phase_permits and (prepare or not resume):
        raise ValueError("Shared screened permits require the original checkpoints")
    cohorts, output, plan = stage(root, runtime, write_inputs=not prepare)
    if prepare:
        print("P1_SCREENED_PLAN", json.dumps(dict(Counter(row["family"] for row in plan["slots"]))), flush=True)
        return
    pin_recovery(root / FRESH / PROTOCOL, output, plan, resume=resume)
    with TemporaryDirectory(prefix="taskforge-188-screened-") as directory:
        validation = asyncio.create_task(
            drive(
                root, output, cohorts, Path(directory), "chat", False, resume, None, True,
                stage="p1", wave=WAVE, chat_concurrency=4, adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=True, preserve_driver_index=resume, packet_judge=True, together_teachers=True,
                shared_phase_slots=8 if share_phase_permits else None,
            )
        )
        while not validation.done():
            done, _ = await asyncio.wait({validation}, timeout=60)
            counts = publish_checked_outputs(plan["slots"])
            print("P1_SCREENED_PROGRESS", json.dumps(counts, sort_keys=True), flush=True)
            if done:
                await validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--share-phase-permits", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(
        run(arguments.root, arguments.runtime, prepare=arguments.prepare, resume=arguments.resume,
            share_phase_permits=arguments.share_phase_permits)
    )


if __name__ == "__main__":
    main()
