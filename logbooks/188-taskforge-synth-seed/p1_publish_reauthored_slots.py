# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish digest-bound validity retries without replacing accepted pilot slots."""

import json
import sys
from collections import Counter
from hashlib import sha256

from p1_decon import read, write
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, difficulty_receipt, input_key
from taskforge.model.workpiece import Terminal

WAVES = {"agentic": "agentic-rno-v1", "chat": "chat-infra-rno-v1"}


def publish(pilot, phase, runtime):
    runs = pilot / phase
    output = pilot / "reauthor" / WAVES[phase]
    plan = read(output / "plan.json")
    if plan["packet_sha256"] != FINAL_PACKET_SHA or plan["runtime"] != runtime:
        raise ValueError("Validity replay publication must use its exact runtime and packet")
    entries = {row["proposal"]: row for row in plan["items"]}
    if len(entries) != len(plan["items"]):
        raise ValueError("A re-authoring source was registered more than once")
    previous = effective_slots(runs)
    destination = pilot / f"protocol/slot-retries/accepted-{phase}-{WAVES[phase]}.json"
    existing = read(destination)["slots"] if destination.exists() else []
    indexed = {row["original_status"]: row for row in existing}
    outcomes = Counter()
    accepted_bands = Counter()
    for manifest in (output / "driver-inputs/*/sample.json").glob():
        for row in read(manifest)["sample"]:
            proposal = row["proposal"]
            entry = entries[proposal]
            directory = output / manifest.parent.name / str(input_key(proposal))
            status_path = directory / "status.json"
            if not status_path.exists():
                outcomes["pending"] += 1
                continue
            terminal = read(status_path)["terminal"]
            if terminal != Terminal.ACCEPTED:
                outcomes[terminal or "active"] += 1
                continue
            piece = WORKPIECE.validate_json((directory / "workpiece.json").read_bytes())
            if piece.terminal is not Terminal.ACCEPTED or piece.submission is None:
                raise ValueError("Accepted status lacks its final re-authored submission")
            measured = difficulty_receipt(piece.difficulty)
            if not measured:
                raise ValueError("Final re-authoring evidence must include measured difficulty")
            original = entry["original_status"]
            digest = piece.submission.digest
            if original in indexed:
                if indexed[original]["final_digest"] != digest:
                    raise ValueError("A previously published retry digest changed")
                outcomes["retained"] += 1
                continue
            prior = previous.get(original, {}).get("replacement_status", original)
            if read(StoragePath(prior))["terminal"] == Terminal.ACCEPTED:
                outcomes["accepted_slot_preserved"] += 1
                continue
            if (
                not original.startswith(str(runs) + f"/v11-fresh-{entry['family']}-")
                or read(StoragePath(prior))["terminal"] != Terminal.ABANDONED
                or sha256(StoragePath(proposal).read_bytes()).hexdigest() != entry["proposal_sha256"]
            ):
                raise ValueError("Retry evidence no longer binds the exact abandoned slot and source")
            checked = output / "checked" / digest / "status.json"
            write(
                checked,
                {
                    "terminal": Terminal.ACCEPTED.value,
                    "difficulty": measured,
                    "final_digest": digest,
                    "source_finding": None,
                },
            )
            indexed[original] = {
                "original_status": original,
                "previous_effective_status": prior,
                "replacement_status": str(checked),
                "replacement_workpiece": str(directory / "workpiece.json"),
                "replacement_event_log": str(directory / "events.jsonl"),
                "replacement_proposal": proposal,
                "replacement_seed_evidence": proposal,
                "replacement_seed_sha256": entry["proposal_sha256"],
                "final_digest": digest,
                "family": entry["family"],
                "runtime": runtime,
                "receipt": str(output / "plan.json"),
                "retry_reason": entry["retry_reason"],
            }
            outcomes["published"] += 1
            accepted_bands[f"{entry['family']}/{measured['band']}"] += 1
    if indexed:
        write(
            destination,
            {
                "packet_sha256": FINAL_PACKET_SHA,
                "runtime": runtime,
                "receipt": str(output / "plan.json"),
                "slots": list(indexed.values()),
            },
        )
    print(
        "P1_REAUTHORED_PUBLISH",
        phase,
        json.dumps(
            {
                "published_total": len(indexed),
                "outcomes": outcomes,
                "new_bands": accepted_bands,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    publish(StoragePath(sys.argv[1]), sys.argv[2], sys.argv[3])
