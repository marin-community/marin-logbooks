# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume one terminally held original chat slot under the pinned verifier contract."""

import argparse
import asyncio
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from p0_driver import drive
from p1_decon import read, write
from p1_driver import CHAT, groups
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key

MODES = {"imo-answerbench": ("math",), "frontierscience-research": ("judge",)}


async def resume(root, runtime, family, slot):
    pilot = root / "p1/fresh-v11"
    run = pilot / "chat"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("The held replay requires the reviewed packet pin")
    registered = root / "p1/driver-inputs/chat"
    cohorts, _ = groups(root, "chat", CHAT)
    candidates = []
    for index, ((group, role, _), proposals) in enumerate(cohorts.items(), 1):
        if group != family:
            continue
        cohort = f"{family}-{role}-{index:02d}"
        name = f"v11-fresh-{cohort}"
        sample = registered / name / "sample.json"
        manifest = read(sample)["sample"]
        if [row["proposal"] for row in manifest] != proposals:
            raise ValueError("The replay cohort differs from its original registered author inputs")
        for row in manifest:
            key = input_key(row["proposal"])
            if key.name == slot:
                candidates.append((cohort, row, run / name / str(key) / "status.json"))
    ((cohort, selected, status),) = candidates
    if str(status) in effective_slots(run) or read(status)["terminal"] != "held":
        raise ValueError("The replay targets only an original held checkpoint")
    piece_path = status.parent / "workpiece.json"
    previous = sha256(piece_path.read_bytes()).hexdigest()
    plan = pilot / "protocol/held-resumes" / f"{family}-{slot}" / "plan-1848.json"
    if plan.exists():
        raise ValueError("Create a separate receipt for any subsequent held resume")
    write(plan, {
        "packet_sha256": FINAL_PACKET_SHA, "runtime": runtime, "original_status": str(status),
        "previous_workpiece_sha256": previous, "proposal": selected["proposal"], "rank": selected["rank"],
    })
    with TemporaryDirectory(prefix="p1-held-slot-") as work:
        await drive(
            root, run, cohorts, Path(work), "chat", False, True, cohort, False,
            stage="p1", wave="v11-fresh", chat_concurrency=1, quality_checks=True,
            preserve_driver_index=True, ranks=(selected["rank"],), packet_judge=True, together_teachers=True,
            shared_phase_slots=1, allowed_verifier_modes=MODES[family],
        )
    piece = WORKPIECE.validate_json(piece_path.read_bytes())
    report = {"terminal": piece.terminal, "workpiece_sha256": sha256(piece_path.read_bytes()).hexdigest(),
              "final_digest": piece.submission.digest if piece.submission else None}
    write(plan.parent / "outcome-1848.json", report)
    print("P1_HELD_SLOT_RESUME", family, slot, report["terminal"], report["final_digest"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("family", choices=tuple(MODES))
    parser.add_argument("slot")
    args = parser.parse_args()
    asyncio.run(resume(args.root, args.runtime, args.family, args.slot))
