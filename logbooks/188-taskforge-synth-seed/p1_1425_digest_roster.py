# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal and read back the effective roster of accepted P1 submission digests."""

import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256

from p1_decon import read
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots, slot_status_paths
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE
from taskforge.model.workpiece import Terminal


def roster_workpiece(pilot: StoragePath, locator: str) -> StoragePath:
    """Read a pilot-relative or absolute checkpoint locator within the P1 storage root."""
    path = StoragePath(locator)
    if path.scheme is None and not path.rooted:
        path = pilot / locator
    if not path.is_relative_to(pilot.parent) or ".." in path.segments:
        raise ValueError("Accepted checkpoint must be under the P1 storage root")
    return path


def accepted_record(pilot, phase, original, status, replacement):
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
    piece = WORKPIECE.validate_json(path.read_bytes())
    if piece.terminal != Terminal.ACCEPTED or piece.submission is None:
        raise ValueError("An accepted status has no accepted submission")
    digest = piece.submission.digest
    if expected is not None and expected != digest:
        raise ValueError("An accepted submission differs from its roster digest")
    return {
        "phase": phase,
        "family": family,
        "slot": str(StoragePath(original).relative_to(pilot)),
        "workpiece": path.relative_to(pilot) if path.is_relative_to(pilot) else str(path),
        "final_digest": digest,
    }


def main():
    pilot = StoragePath(sys.argv[1])
    if len(sys.argv) > 2:
        due = datetime.fromisoformat(sys.argv[2]).timestamp()
        time.sleep(max(0, due - time.time()))
    seal(pilot)


def seal(pilot: StoragePath):
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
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
        jobs.extend((pilot, phase, original, status, replacements.get(original)) for original, status in paths)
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
