# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure additional PDBThink geometries using the pinned native pilot contract."""
import sys

from iris.client.client import iris_ctx
from p0_driver import RNO_MODELS, RNO_ROUTES
from p1_decon import read
from p1_direct_materialization import publish_acceptances, run_materialization
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_native_remaining import archived_receipts
from p1_rno_resize import wait_for_writer
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath

FAMILY = "pdbthink"

def main():
    root = StoragePath(sys.argv[1])
    runtime, prior_writer = sys.argv[2:4]
    teachers = tuple(job + "/0" for job in sys.argv[4:6])
    wait_for_writer(prior_writer)
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("PDBThink refill requires the approved V11 pilot")
    client = iris_ctx().client
    for route, task, model in zip(RNO_ROUTES, teachers, RNO_MODELS, strict=True):
        if not any(item.task_id == task and item.metadata.get("model") == model
                   for item in client.list_endpoint_instances(route)):
            raise ValueError("A pinned teacher alias is unavailable")
    base = pilot / "direct-materialization" / FAMILY
    receipt = base / "screened-refill-writer/receipt.json"
    checked_roster = effective_slots(pilot / "chat")
    occupied = frozenset(key for key, row in checked_roster.items() if row.get("final_digest"))
    tried = frozenset(
        item["proposal"] for _, report in archived_receipts(base)
        for item in (*report.get("items", ()), *report.get("retained_canary", ()))
    )
    canary_path = base / "canary-rno-screened-refill/receipt.json"
    scale = len(sys.argv) > 6 and sys.argv[6] == "scale"
    output = base / ("scale-rno-screened-refill" if scale else "canary-rno-screened-refill")
    if not (output / "receipt.json").exists():
        run_materialization(
            root, output, runtime, FAMILY, canary_receipt=canary_path if scale else None,
            spare_slots=8 if scale else 3, teacher_routes=RNO_ROUTES, teacher_tasks=teachers,
            daytona_api_key_env="DAYTONA_RL_API_KEY", excluded_slots=occupied,
            attempted_proposals=tried, structure_refill_receipt=receipt,
        )
    accepted = publish_acceptances(pilot, output / "receipt.json", runtime)
    print("P1_PDB_SCREENED_REFILL_PUBLISHED", accepted, flush=True)

if __name__ == "__main__":
    main()
