# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-author the 27 abandoned agentic slots without changing the original checkpoints."""

import asyncio
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.client.client import iris_ctx
from p0_driver import RNO_MODELS, RNO_ROUTES, drive
from p1_decon import read, write
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_resize import resume_plan
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, difficulty_receipt, input_key
from taskforge.model.workpiece import Terminal

WAVE = "v11-agentic-validity-retry"
PERMITS = 12
FAMILIES = ("tb2", "ot-tblite")


def plan(root, runs):
    """Bind each retry to one terminal abandoned slot and its original proposal."""
    replacements = effective_slots(runs)
    groups = defaultdict(list)
    entries = []
    for sample in sorted((root / "p1/driver-inputs/agentic/v11-fresh-*/sample.json").glob(), key=str):
        for row in read(sample)["sample"]:
            proposal = row["proposal"]
            key = input_key(proposal)
            family = key.parts[0]
            if family not in FAMILIES:
                continue
            prefix = runs / sample.parent.name / str(key)
            status = prefix / "status.json"
            if str(status) in replacements or read(status)["terminal"] != Terminal.ABANDONED:
                continue
            old = WORKPIECE.validate_json((prefix / "workpiece.json").read_bytes())
            if old.terminal is not Terminal.ABANDONED:
                raise ValueError("Abandoned status differs from the original workpiece")
            role = "deepseek" if "-deepseek-" in sample.parent.name else "mistral"
            file = StoragePath(proposal)
            resources = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed")
            image = read(resources / "env.json")["docker_image"]
            group = family, role, image
            groups[group].append(proposal)
            entries.append(
                {
                    "original_status": str(status),
                    "proposal": proposal,
                    "proposal_sha256": sha256(file.read_bytes()).hexdigest(),
                    "family": family,
                    "author_role": role,
                    "image": image,
                    "retry_reason": "terminal_validity_abandonment",
                }
            )
    if len(entries) != 27 or len({row["original_status"] for row in entries}) != 27:
        raise ValueError("The agentic retry requires the original 27 unaccepted slots")
    return groups, entries


def main():
    root = StoragePath(sys.argv[1])
    runtime = sys.argv[2]
    roots = tuple(path + "/0" for path in sys.argv[3:5])
    resize = len(sys.argv) == 7
    permits = int(sys.argv[5]) if resize else PERMITS
    if not 1 <= permits <= 24:
        raise ValueError("RNO retry permits must be between 1 and 24")
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Agentic recovery requires the exact approved V11 packet")
    client = iris_ctx().client
    for route, task, model in zip(RNO_ROUTES, roots, RNO_MODELS, strict=True):
        if not any(
            item.task_id == task and item.metadata.get("model") == model
            for item in client.list_endpoint_instances(route)
        ):
            raise ValueError("A checked RNO teacher registration is unavailable")
    output = pilot / "reauthor" / "agentic-rno-v1"
    if resize:
        groups, previous = resume_plan(output, runtime, sys.argv[6], permits)
        entries = previous["items"]
    else:
        groups, entries = plan(root, pilot / "agentic")
    metadata = {
        "runtime": runtime,
        "packet_sha256": FINAL_PACKET_SHA,
        "workpiece_permits": permits,
        "sandbox_provider": "daytona_rl_declarative",
        "teacher_routes": RNO_ROUTES,
        "difficulty_use": "measurement",
        "items": entries,
    }
    if not resize:
        write(output / "plan.json", metadata)
    print("P1_AGENTIC_REAUTHOR_QUEUED", len(entries), dict(Counter(row["family"] for row in entries)), flush=True)
    with TemporaryDirectory(prefix="taskforge-188-agentic-reauthor-") as directory:
        asyncio.run(
            drive(
                root,
                output,
                groups,
                Path(directory),
                "agentic",
                False,
                False,
                None,
                True,
                stage="p1",
                wave=WAVE,
                quality_checks=True,
                packet_judge=True,
                chat_concurrency=4 if resize else None,
                shared_phase_slots=permits,
                preserve_driver_index=resize,
                shared_teacher_routes=RNO_ROUTES,
                shared_teacher_tasks=roots,
                daytona_api_key_env="DAYTONA_RL_API_KEY",
            )
        )
    outcomes, bands = record_reauthored_outcomes(output, WAVE, groups, entries)
    write(output / "receipt.json", {**metadata, "outcomes": outcomes, "accepted_bands": bands})
    print("P1_AGENTIC_REAUTHOR_RESULT", json.dumps({"outcomes": outcomes, "bands": bands}, sort_keys=True), flush=True)


def record_reauthored_outcomes(output, wave, groups, entries):
    """Bind every terminal retry to its exact workpiece and measured difficulty."""
    by_proposal = {row["proposal"]: row for row in entries}
    outcomes, bands = Counter(), Counter()
    for index, ((family, role, _), sources) in enumerate(groups.items(), 1):
        cohort = output / f"{wave}-{family}-{role}-{index:02d}"
        for proposal in sources:
            path = cohort / str(input_key(proposal)) / "workpiece.json"
            workpiece = WORKPIECE.validate_json(path.read_bytes())
            if workpiece.terminal is None:
                raise ValueError("Re-authoring has a nonterminal workpiece")
            difficulty = difficulty_receipt(workpiece.difficulty)
            digest = (
                workpiece.submission.digest if workpiece.terminal is Terminal.ACCEPTED and workpiece.submission else None
            )
            if workpiece.terminal is Terminal.ACCEPTED and (not digest or not difficulty):
                raise ValueError("Accepted re-authoring lacks its measured receipt")
            outcomes[f"{family}/{workpiece.terminal}"] += 1
            if digest:
                bands[f"{family}/{difficulty['band']}"] += 1
            by_proposal[proposal].update(
                workpiece=str(path),
                status=str(path.parent / "status.json"),
                terminal=str(workpiece.terminal),
                difficulty=difficulty,
                final_digest=digest,
            )
    return outcomes, bands


if __name__ == "__main__":
    main()
