# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run remaining seed-bound native candidates on the checked RNO teacher routes."""

import json
import sys

from iris.client.client import iris_ctx
from p0_driver import RNO_MODELS, RNO_ROUTES
from p1_decon import read
from p1_direct_materialization import publish_acceptances, run_materialization
from p1_driver import CHAT
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath

NO_CANDIDATES = "There are no additional qualified unaccepted slots in this family"
PERMITS = 12


def archived_receipts(base):
    paths = (*((base / "*/receipt.json").glob()), *((base / "*/scale-ready.json").glob()))
    for path in sorted(paths, key=str):
        result = read(path)
        if result.get("packet_sha256") == FINAL_PACKET_SHA:
            yield path, result


def native_remaining():
    root, runtime = StoragePath(sys.argv[1]), sys.argv[2]
    roots = tuple(path + "/0" for path in sys.argv[3:5])
    requested = tuple(sys.argv[5:]) or CHAT
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Native production requires the approved V11 packet")
    client = iris_ctx().client
    for route, expected, model in zip(RNO_ROUTES, roots, RNO_MODELS, strict=True):
        if not any(
            item.task_id == expected and item.metadata.get("model") == model
            for item in client.list_endpoint_instances(route)
        ):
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
            key
            for key, row in effective_slots(pilot / "chat").items()
            if row.get("family") == family and row.get("final_digest")
        )
        tried = frozenset(
            item["proposal"]
            for _, receipt in receipts
            for item in (*receipt.get("items", ()), *receipt.get("retained_canary", ()))
        )
        prior_canaries = [
            (path, receipt)
            for path, receipt in receipts
            if receipt.get("accepted")
            and ("canary" in path.parent.name or receipt.get("mode") == "canary")
            and all("original_status" in row for row in receipt["items"])
        ]
        prior = prior_canaries[-1] if prior_canaries else None
        mode = "scale" if prior else "canary"
        output = base / f"{mode}-rno-1010"
        existing = output / "receipt.json"
        if existing.exists():
            continue
        try:
            run_materialization(
                root,
                output,
                runtime,
                family,
                canary_receipt=prior[0] if prior else None,
                canary_runtime=prior[1]["runtime"] if prior else None,
                spare_slots=PERMITS if prior else 2,
                teacher_routes=RNO_ROUTES,
                daytona_api_key_env="DAYTONA_RL_API_KEY",
                teacher_tasks=roots,
                excluded_slots=occupied,
                attempted_proposals=tried,
            )
        except ValueError as error:
            if str(error) != NO_CANDIDATES:
                raise
            print("P1_NATIVE_REMAINING", family, "no additional qualified inputs", flush=True)
            continue
        result = read(existing)
        count = publish_acceptances(pilot, existing, runtime)
        print(
            "P1_NATIVE_REMAINING",
            family,
            json.dumps(
                {
                    "mode": mode,
                    "attempted": result["attempted"],
                    "accepted": result["accepted"],
                    "outcomes": result["outcomes"],
                    "bands": result["bands"],
                    "published_family": count,
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    native_remaining()
