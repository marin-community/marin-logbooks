# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume a fixed pilot plan after its previous Iris writer has stopped."""

import time
from collections import defaultdict

from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import TERMINAL_JOB_STATES
from p1_decon import read, write
from p1_resume_final_ifbench import FINAL_PACKET_SHA


def wait_for_writer(job_id):
    client = iris_ctx().client
    job = JobName.from_wire(job_id)
    print("P1_RNO_RESIZE_WAIT", job.name, flush=True)
    while client.job_state(job) not in TERMINAL_JOB_STATES:
        time.sleep(5)
    print("P1_RNO_RESIZE_READY", job.name, flush=True)


def resume_plan(output, runtime, previous, permits):
    plan = read(output / "plan.json")
    if plan["runtime"] != runtime or plan["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Resizing requires the existing packet and runtime pins")
    groups = defaultdict(list)
    for item in plan["items"]:
        groups[item["family"], item["author_role"], item["image"]].append(item["proposal"])
    wait_for_writer(previous)
    write(output / f"permit-resize-{permits}.json", {
        "packet_sha256": FINAL_PACKET_SHA, "runtime": runtime,
        "previous_job": previous, "previous_permits": plan["workpiece_permits"],
        "workpiece_permits": permits, "slots": len(plan["items"]),
    })
    return groups, plan
