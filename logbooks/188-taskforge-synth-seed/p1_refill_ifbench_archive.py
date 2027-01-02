# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canary native IFBench tasks from the screened shortlist beyond the original 56."""

import argparse
import json
from collections import defaultdict, deque
from hashlib import sha256

from p1_chat_seeds import AUTHOR_REQUESTS, records
from p1_decon import read
from p1_direct_materialization import DirectInput, available_instructions, publish_acceptances, run_materialization
from p1_ifbench_direct import verified_instruction_task
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from p1_seeds import family_quality_inputs, qualified_seed_rows
from p1_specialized import render_proposals, seal_proposals
from rigging.filesystem.storage_path import StoragePath

FAMILY = "ifbench"


def available_slots(pilot: StoragePath, prior: dict) -> dict:
    effective = effective_slots(pilot / "chat")
    retained = {row["original_status"] for row in prior["items"] if row.get("digest")}
    by_namespace = defaultdict(deque)
    for slot, seed in available_instructions(pilot):
        original = slot["original_status"]
        if (
            original not in retained
            and effective[original]["replacement_status"] == slot["replacement_status"]
        ):
            by_namespace[seed["capability_category"]].append(slot)
    return by_namespace


def select_inputs(candidates: list[dict], slots: dict, prior: dict, *, scale: bool) -> tuple[DirectInput, ...]:
    used = {row["proposal"] for row in prior["items"]}
    selection = []
    chosen = set()
    for entry in candidates:
        proposal = entry["proposal"]
        namespace = entry["capability_category"]
        if proposal in used or (not scale and namespace in chosen) or not slots[namespace]:
            continue
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        seed = json.loads(payload)
        if seed["seed_qualification"] != entry["seed_qualification"] or seed["capability_category"] != namespace:
            raise ValueError("IFBench archive proposal differs from its qualified namespace or source")
        digest = sha256(payload).hexdigest()
        task, controls = verified_instruction_task(digest[:24], seed)
        slot = slots[namespace].popleft()
        selection.append(DirectInput(
            slot["key"], slot["original_status"], proposal, slot["replacement_status"],
            str(evidence), digest, namespace, task, controls,
        ))
        chosen.add(namespace)
    return tuple(selection)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("--scale", action="store_true")
    parser.add_argument("--canary-runtime")
    parser.add_argument("--draw", type=int, default=1)
    parser.add_argument("--manifest", type=StoragePath)
    parser.add_argument("--wave")
    args = parser.parse_args()
    if args.draw < 1 or (args.draw != 1 and not args.scale):
        parser.error("Additional draws apply to the measured scale wave")
    if args.canary_runtime and not args.scale:
        parser.error("An earlier canary runtime applies to the measured scale wave")
    if bool(args.manifest) != bool(args.wave) or (args.wave and not args.wave.replace("-", "").isalnum()):
        parser.error("A fresh manifest requires a separate wave name using letters, digits and hyphens")
    pilot = args.root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("IFBench archive canary requires the approved packet")
    manifest = args.manifest or args.root / "p1/refill-1705/ifbench-archive/qualified-seeds.json"
    seeds = qualified_seed_rows(manifest, FAMILY)
    if not seeds:
        raise ValueError("IFBench direct materialization requires qualified seeds")
    base = pilot / "direct-materialization" / FAMILY / (args.wave or "archived-reserve-1710")
    writer = base / "writer" / FAMILY
    sample = writer / "sample.json"
    if not sample.exists():
        rendered, rows = render_proposals(FAMILY, records(seeds, FAMILY), AUTHOR_REQUESTS[FAMILY], output=writer.parent)
        seal_proposals(FAMILY, writer, rendered, rows, set(), primary_count=min(8, len(rendered)))
    inventory = read(sample)
    candidates = [*inventory["sample"], *inventory["reserve"]]
    family_quality_inputs(FAMILY, candidates)
    if any(entry["seed_qualification"] != seeds[0]["seed_qualification"] for entry in candidates):
        raise ValueError("IFBench archive proposals lost their manifest pin")
    canary = base / "canary/receipt.json"
    prior = read(canary) if args.scale else {"items": []}
    earlier_draws = [
        read(base / ("scale" if draw == 1 else f"scale-r{draw}") / "receipt.json")
        for draw in range(1, args.draw)
    ]
    history = {"items": [*prior["items"], *(row for result in earlier_draws for row in result["items"])]}
    selection = select_inputs(candidates, available_slots(pilot, prior), history, scale=args.scale)
    if not selection:
        print("P1_IFBENCH_ARCHIVE_NO_OPEN_SLOTS", flush=True)
        return
    output = base / ("scale" if args.scale else "canary")
    if args.draw > 1:
        output = base / f"scale-r{args.draw}"
    run_materialization(
        args.root, output, args.runtime, FAMILY, spare_slots=min(4, len(selection)),
        canary_receipt=canary if args.scale else None, canary_runtime=args.canary_runtime, refill_inputs=selection,
    )
    count = publish_acceptances(pilot, output / "receipt.json", args.runtime)
    print("P1_IFBENCH_ARCHIVE_PUBLISH", count, flush=True)


if __name__ == "__main__":
    main()
