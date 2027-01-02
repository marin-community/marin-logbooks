# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the calibrated checks on a certified, independently screened ARC reserve."""

import argparse
import json
from hashlib import sha256

from p1_1405_author_publish import publish_screened_direct
from p1_arc import FAMILY, INSTRUCTIONS, records
from p1_arc_direct import verified_grid_task
from p1_decon import read
from p1_direct_materialization import DirectInput, abandoned_slots, run_materialization
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from p1_seeds import qualified_seed_rows
from p1_specialized import render_proposals, seal_proposals
from rigging.filesystem.storage_path import StoragePath


def earlier_attempts(runs, runtime, manifest_sha256):
    attempted = set()
    for run in runs:
        receipt = read(run / "receipt.json")
        if (
            receipt["family"] != FAMILY or receipt["runtime"] != runtime
            or receipt["packet_sha256"] != FINAL_PACKET_SHA
        ):
            raise ValueError("ARC scale history differs from the validated runtime and packet")
        for item in receipt["items"]:
            evidence = StoragePath(item["seed_evidence"]).read_bytes()
            seed = json.loads(evidence)
            if (
                sha256(evidence).hexdigest() != item["seed_sha256"]
                or seed["seed_qualification"]["sha256"] != manifest_sha256
            ):
                raise ValueError("ARC scale history differs from the certified source")
            attempted.add(seed["seed_id"])
    return attempted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("manifest", type=StoragePath)
    parser.add_argument("manifest_sha256")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--scale", type=int)
    args = parser.parse_args()
    if args.scale is not None and args.scale < 1:
        parser.error("Scale draw numbers start at one")
    pilot = args.root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Native ARC requires the approved P1 launch packet")
    base = pilot / "direct-materialization/arc-agi-2"
    pin = args.manifest_sha256[:12]
    canary = base / f"certified-canary-{pin}"
    output = base / f"certified-scale-{pin}-r{args.scale}" if args.scale else canary
    sources = qualified_seed_rows(args.manifest, FAMILY)
    if any(row["seed_qualification"]["sha256"] != args.manifest_sha256 for row in sources):
        raise ValueError("The ARC reserve differs from its certified manifest")
    if args.screen:
        publish_screened_direct(pilot, output, args.runtime, FAMILY)
        return
    attempted = set()
    screened_canary = canary / "final-digest-screen/receipt.json" if args.scale else None
    if screened_canary is not None:
        published = read(screened_canary)
        if not published["items"] or published["runtime"] != args.runtime or published["family"] != FAMILY:
            raise ValueError("ARC scale requires a published canary on the same runtime")
        previous = [base / f"certified-scale-{pin}-r{draw}" for draw in range(1, args.scale)]
        attempted = earlier_attempts([canary, *previous], args.runtime, args.manifest_sha256)
    occupied = effective_slots(pilot / "chat")
    open_slots = [(key, status) for key, status in abandoned_slots(args.root, FAMILY) if status not in occupied]
    candidates = list(records([row for row in sources if row["seed_id"] not in attempted]))
    candidates = candidates[:len(open_slots) if args.scale else min(4, len(open_slots))]
    if not candidates:
        raise ValueError("No certified archive candidate has an open ARC slot")
    writer = output / "writer"
    sample = writer / FAMILY / "sample.json"
    if not sample.exists():
        rendered, seeds = render_proposals(FAMILY, candidates, INSTRUCTIONS, output=writer)
        seal_proposals(FAMILY, sample.parent, rendered, seeds, set(), primary_count=len(candidates))
    inputs = []
    for entry, (key, original) in zip(read(sample)["sample"], open_slots[: len(candidates)], strict=True):
        proposal = entry["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        seed = json.loads(payload)
        if seed["seed_qualification"]["sha256"] != args.manifest_sha256:
            raise ValueError("The ARC proposal no longer binds to the certified reserve")
        digest = sha256(payload).hexdigest()
        built = verified_grid_task(digest[:24], seed)
        if built is None:
            raise ValueError("The archived ARC witness no longer reproduces the target")
        task, controls = built
        inputs.append(DirectInput(
            key, original, proposal, original, str(evidence), digest, seed["rule_class"], task, controls,
        ))
    run_materialization(
        args.root, output, args.runtime, FAMILY, spare_slots=min(4, len(inputs)), refill_inputs=tuple(inputs),
        canary_receipt=screened_canary,
    )


if __name__ == "__main__":
    main()
