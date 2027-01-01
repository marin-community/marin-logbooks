# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run remaining seed-bound native candidates on the checked RNO teacher routes."""

import json
from hashlib import sha256
import sys

from iris.client.client import iris_ctx
from p0_driver import RNO_MODELS, RNO_ROUTES
from p1_decon import read
from p1_direct_materialization import publish_acceptances, run_materialization
from p1_driver import CHAT
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_resize import wait_for_writer
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath

NO_CANDIDATES = "There are no additional qualified unaccepted slots in this family"
PERMITS = 12


def archived_receipts(base):
    directories = {
        receipt.parent for name in ("receipt.json", "scale-ready.json") for receipt in (base / f"*/{name}").glob()
    }
    for directory in sorted(directories, key=str):
        receipt = directory / "receipt.json"
        seal = directory / "scale-ready.json"
        original = receipt.read_bytes() if receipt.exists() else None
        if seal.exists():
            checked = read(seal)
            if checked.get("packet_sha256") == FINAL_PACKET_SHA and (
                original is None or checked.get("original_receipt_sha256") == sha256(original).hexdigest()
            ):
                yield seal, checked
                continue
        if original is not None:
            result = json.loads(original)
            if result.get("packet_sha256") == FINAL_PACKET_SHA:
                yield receipt, result


def native_remaining():
    root, runtime = StoragePath(sys.argv[1]), sys.argv[2]
    roots = tuple(root + "/0" for root in sys.argv[3:5])
    options = list(sys.argv[5:])
    permits = int(options.pop(0)) if options and options[0].isdigit() else PERMITS
    if not 1 <= permits <= 24:
        raise ValueError("Native RNO permits must be between 1 and 24")
    instruction_reserves = "--ifbench-reserve" in options
    if instruction_reserves:
        options.remove("--ifbench-reserve")
    primary_structures = "--pdbthink-primary" in options
    if primary_structures:
        options.remove("--pdbthink-primary")
    resume = "--resume-writer" in options
    if resume:
        index = options.index("--resume-writer")
        writer = options[index + 1]
        del options[index : index + 2]
        wait_for_writer(writer)
    requested = tuple(options) or CHAT
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Native production requires the approved V11 packet")
    client = iris_ctx().client
    for route, expected, model in zip(RNO_ROUTES, roots, RNO_MODELS, strict=True):
        if not any(item.task_id == expected and item.metadata.get("model") == model
                   for item in client.list_endpoint_instances(route)):
            raise ValueError("The checked RNO teacher registration is unavailable")

    for family in requested:
        if family == "mrcr":
            print("P1_NATIVE_REMAINING", family, "all 50 slots are accepted", flush=True)
            continue
        if family not in CHAT:
            raise ValueError(f"Expected a chat family, got {family}")
        base = pilot / "direct-materialization" / family
        if family == "livecodebench" and not (base / "scale-v2/receipt.json").exists():
            print("P1_NATIVE_REMAINING", family, "existing BATCH scale still owns its candidates", flush=True)
            continue
        receipts = list(archived_receipts(base))
        occupied = frozenset(
            key for key, row in effective_slots(pilot / "chat").items() if row.get("family") == family
            and row.get("final_digest")
        )
        archived = [item for _, receipt in receipts
                    for item in (*receipt.get("items", ()), *receipt.get("retained_canary", ()))]
        if any("proposal" not in item for item in archived):
            print("P1_NATIVE_REMAINING", family, "legacy receipt lacks an exact source pin", flush=True)
            continue
        tried = frozenset(item["proposal"] for item in archived)
        prior_canaries = [
            (path, receipt) for path, receipt in receipts
            if receipt.get("accepted") and ("canary" in path.parent.name or receipt.get("mode") == "canary")
            and all("original_status" in row for row in receipt["items"])
        ]
        prior = prior_canaries[-1] if prior_canaries else None
        mode = "scale" if prior else "canary"
        suffix = "rno-primary-1045" if family == "pdbthink" and primary_structures else "rno-1010"
        if family == "ifbench" and instruction_reserves:
            suffix = "rno-instruction-reserve"
        output = base / f"{mode}-{suffix}"
        existing = output / "receipt.json"
        if existing.exists():
            continue
        try:
            run_materialization(
                root, output, runtime, family,
                canary_receipt=prior[0] if prior else None,
                canary_runtime=prior[1]["runtime"] if prior else None,
                spare_slots=permits if prior else min(2, permits),
                teacher_routes=RNO_ROUTES, daytona_api_key_env="DAYTONA_RL_API_KEY",
                teacher_tasks=roots, excluded_slots=occupied, attempted_proposals=tried,
                include_primary_structures=primary_structures,
                include_instruction_reserves=instruction_reserves,
                preserve_driver_index=resume,
            )
        except ValueError as error:
            if str(error) != NO_CANDIDATES:
                raise
            print("P1_NATIVE_REMAINING", family, "no additional qualified inputs", flush=True)
            continue
        result = read(existing)
        count = publish_acceptances(pilot, existing, runtime)
        print("P1_NATIVE_REMAINING", family, json.dumps({
            "mode": mode, "attempted": result["attempted"], "accepted": result["accepted"],
            "outcomes": result["outcomes"], "bands": result["bands"], "published_family": count,
        }, sort_keys=True), flush=True)


if __name__ == "__main__":
    native_remaining()
