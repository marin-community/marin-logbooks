# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal and read back the effective roster of accepted P1 submission digests."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256

from p1_decon import read
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots, slot_status_paths
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, difficulty_receipt
from taskforge.model.review import VALIDATION_RESULT
from taskforge.model.workpiece import Terminal


def roster_workpiece(pilot: StoragePath, locator: str) -> StoragePath:
    """Read a pilot-relative or absolute checkpoint locator within the P1 storage root."""
    path = StoragePath(locator)
    if path.scheme is None and not path.rooted:
        path = pilot / locator
    if not path.is_relative_to(pilot.parent) or ".." in path.segments:
        raise ValueError("Accepted checkpoint must be under the P1 storage root")
    return path


def accepted_record(pilot, phase, original, status, replacement, release=False):
    value = read(status)
    if value["terminal"] != Terminal.ACCEPTED:
        return None
    family = StoragePath(original).parent.parent.name
    if replacement:
        path = roster_workpiece(pilot, replacement["replacement_workpiece"])
        expected = replacement.get("final_digest")
    else:
        path = status.parent / "workpiece.json"
        expected = value.get("final_digest")
    checkpoint = path.read_bytes()
    piece = WORKPIECE.validate_json(checkpoint)
    if piece.terminal != Terminal.ACCEPTED or piece.submission is None:
        raise ValueError("An accepted status has no accepted submission")
    digest = piece.submission.digest
    if expected is not None and expected != digest:
        raise ValueError("An accepted submission differs from its roster digest")
    row = {
        "phase": phase,
        "family": family,
        "slot": str(StoragePath(original).relative_to(pilot)),
        "workpiece": path.relative_to(pilot) if path.is_relative_to(pilot) else str(path),
        "final_digest": digest,
    }
    if release:
        validation = piece.evidence_for(piece.submission)
        difficulty = difficulty_receipt(piece.difficulty)
        if validation is None or difficulty is None:
            raise ValueError("A sealed acceptance requires validation evidence and measured difficulty")
        row["difficulty"] = difficulty
        row["receipts"] = {
            "status_uri": str(status),
            "checkpoint_sha256": sha256(checkpoint).hexdigest(),
            "validation_sha256": sha256(VALIDATION_RESULT.dump_json(validation)).hexdigest(),
            "publication_uri": replacement.get("receipt") if replacement else None,
            "publication_runtime": replacement.get("runtime") if replacement else None,
            "qualified_seed_uri": replacement.get("replacement_seed_evidence") if replacement else None,
            "qualified_seed_sha256": replacement.get("replacement_seed_sha256") if replacement else None,
        }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=StoragePath)
    parser.add_argument("at", nargs="?", type=datetime.fromisoformat)
    parser.add_argument("--release", action="store_true", help="Seal all accepted tasks and their validation evidence")
    args = parser.parse_args()
    if args.at is not None:
        time.sleep(max(0, args.at.timestamp() - time.time()))
    seal(args.pilot, release=args.release)


def seal(pilot: StoragePath, *, release: bool = False):
    launch = read(pilot / "launch.json")
    if launch["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("This roster must identify the reviewed P1 packet")
    jobs = []
    totals = {}
    for phase, planned in (("agentic", 100), ("chat", 850)):
        runs = pilot / phase
        replacements = effective_slots(runs)
        paths = list(slot_status_paths(runs, replacements))
        if len(paths) != planned or len({original for original, _ in paths}) != planned:
            raise ValueError(f"The {phase} roster does not account for exactly {planned} slots")
        totals[phase] = {"planned": planned, "accepted": 0, "families": {}}
        jobs.extend((pilot, phase, original, status, replacements.get(original), release) for original, status in paths)
    with ThreadPoolExecutor(max_workers=20) as pool:
        rows = [row for row in pool.map(lambda job: accepted_record(*job), jobs) if row is not None]
    rows.sort(key=lambda row: (row["phase"], row["family"], row["slot"]))
    counts = Counter((row["phase"], row["family"]) for row in rows)
    for (phase, family), count in sorted(counts.items()):
        totals[phase]["families"][family] = count
        totals[phase]["accepted"] += count
    status = "complete" if all(group["accepted"] == group["planned"] for group in totals.values()) else "partial"
    catalog = {
        "schema_version": 1,
        "packet_sha256": FINAL_PACKET_SHA,
        "roster_status": status,
        "counts": totals,
        "items": rows,
    }
    if release:
        catalog["schema_version"] = 2
        catalog["release_status"] = "sealed"
        catalog["pilot_launch_uri"] = str(pilot / "launch.json")
        catalog["pilot_launch_runtime"] = launch["runtime"]
        for phase, group in totals.items():
            group["bands"] = dict(Counter(row["difficulty"]["band"] for row in rows if row["phase"] == phase))
    contents = json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode()
    checksum = sha256(contents).hexdigest()
    handle = pilot / "accepted-rosters" / f"{checksum}.json"
    if not handle.exists():
        handle.write_text(contents.decode())
    if handle.read_bytes() != contents:
        raise ValueError("Immutable accepted digest roster failed readback")
    print(
        "P1_1425_DIGEST_ROSTER",
        json.dumps(
            {
                "uri": str(handle),
                "sha256": checksum,
                "roster_status": status,
                "counts": totals,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return handle, checksum, catalog


if __name__ == "__main__":
    main()
