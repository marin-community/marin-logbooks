# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-author chat slots with confirmed infrastructure failures in high-abandonment families."""

import asyncio
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.client.client import iris_ctx
from p0_driver import RNO_MODELS, RNO_ROUTES, drive
from p1_decon import read, write
from p1_driver import CHAT
from p1_driver import groups as pilot_groups
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_rno_resize import resume_plan
from p1_rno_agentic_reauthor import record_reauthored_outcomes
from p1_screened_status import effective_slots, slot_status_paths
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome
from taskforge.driver import WORKPIECE, input_key
from taskforge.effects.events import Resolved
from taskforge.effects.log import JsonlSink
from taskforge.model.workpiece import Terminal
from taskforge.resources.grading import GradeCandidate

WAVE = "v11-chat-infra-retry"
PERMITS = 10
KNOWN_INFRA = {
    "shellbox_connection": ("connection refused", "connectwireerror", "command outcome unknown"),
    "sandbox_lost": ("no live container", "machineterminated", "sandbox lifetime", "poddeleted"),
    "verifier_deadline": ("verifier deadline", "verifier timed out", "grading machine exceeded"),
}


def roster(pilot):
    runs = pilot / "chat"
    replacement = effective_slots(runs)
    outcomes = defaultdict(Counter)
    abandoned = {}
    for original, status in slot_status_paths(runs, replacement):
        value = read(status)
        row = replacement.get(original)
        family = row["family"] if row else status.parent.parent.name
        terminal = value["terminal"]
        outcomes[family][terminal] += 1
        if terminal == Terminal.ABANDONED:
            path = StoragePath(row["replacement_workpiece"]) if row else status.parent / "workpiece.json"
            abandoned[original] = (family, path, row)
    return outcomes, abandoned


async def misplaced_longbench(workpiece_path):
    """Confirm the known sandbox-placement failure using this slot's actual grades."""
    rows = await JsonlSink(str(workpiece_path.parent / "events.jsonl")).read()
    in_process_pass = False
    for row in rows:
        event = row.event
        if not isinstance(event, Resolved) or not isinstance(event.request, GradeCandidate):
            continue
        grader = event.request.spec.task.grader
        if getattr(grader, "mode", None) != "mcq":
            continue
        placement = getattr(grader, "placement", None)
        if placement is None and event.value.status is Outcome.GRADED and event.value.reward == 1:
            in_process_pass = True
        elif placement is not None and event.value.status is Outcome.INFRA_ERROR and in_process_pass:
            return "longbench_misplaced_native_mcq"
    return None


def recorded_infra(path):
    piece = WORKPIECE.validate_json(path.read_bytes())
    if piece.terminal is not Terminal.ABANDONED:
        return None
    for evidence in piece.evidence:
        for trial in (*evidence.controls, *evidence.solver):
            grade = trial.grade
            if grade is not None and grade.status is Outcome.INFRA_ERROR and grade.failure:
                return "verifyit/" + str(grade.failure)
    decision = piece.decisions[-1]
    text = " ".join(getattr(decision, "reasons", ())).lower()
    return next((kind for kind, phrases in KNOWN_INFRA.items() if any(term in text for term in phrases)), None)


async def plan_retries(root, pilot):
    outcomes, abandoned = roster(pilot)
    eligible = {family for family, counts in outcomes.items() if counts["abandoned"] > 0.30 * counts.total()}
    checked = [(key, value) for key, value in abandoned.items() if value[0] in eligible]
    with ThreadPoolExecutor(max_workers=10) as executor:
        causes = list(executor.map(recorded_infra, (value[1] for _, value in checked)))
    gate = asyncio.Semaphore(8)

    async def inspect(record, cause):
        _, (family, path, _) = record
        if cause is None and family == "longbench-v2":
            async with gate:
                return await misplaced_longbench(path)
        return cause

    causes = await asyncio.gather(*(inspect(record, cause) for record, cause in zip(checked, causes, strict=True)))
    original_groups, _ = pilot_groups(root, "chat", CHAT)
    by_source = {source: group for group, sources in original_groups.items() for source in sources}
    mapping = {}
    for sample in sorted((root / "p1/driver-inputs/chat/v11-fresh-*/sample.json").glob(), key=str):
        for row in read(sample)["sample"]:
            source = row["proposal"]
            path = pilot / "chat" / sample.parent.name / str(input_key(source)) / "status.json"
            mapping[str(path)] = source
    cohorts = defaultdict(list)
    inputs = []
    for (original, (family, _, replacement)), cause in zip(checked, causes, strict=True):
        if cause is None:
            continue
        original_source = mapping[original]
        group = by_source[original_source]
        proposal = replacement["replacement_proposal"] if replacement else original_source
        if family != group[0]:
            raise ValueError("Retry family and original proposal disagree")
        cohorts[group].append(proposal)
        inputs.append(
            {
                "original_status": original,
                "family": family,
                "proposal": proposal,
                "proposal_sha256": sha256(StoragePath(proposal).read_bytes()).hexdigest(),
                "retry_reason": cause,
                "author_role": group[1],
                "image": group[2],
            }
        )
    print(
        "P1_CHAT_INFRA_ELIGIBILITY",
        json.dumps(
            {
                "abandoned_by_family": {family: outcomes[family]["abandoned"] for family in sorted(eligible)},
                "confirmed_slots": Counter(f"{row['family']}/{row['retry_reason']}" for row in inputs),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return cohorts, inputs


def main():
    root, runtime = StoragePath(sys.argv[1]), sys.argv[2]
    roots = tuple(path + "/0" for path in sys.argv[3:5])
    resize = len(sys.argv) == 7
    permits = int(sys.argv[5]) if resize else PERMITS
    if not 1 <= permits <= 24:
        raise ValueError("RNO retry permits must be between 1 and 24")
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Chat recovery requires the exact approved packet")
    client = iris_ctx().client
    for route, task, model in zip(RNO_ROUTES, roots, RNO_MODELS, strict=True):
        if not any(
            item.task_id == task and item.metadata.get("model") == model
            for item in client.list_endpoint_instances(route)
        ):
            raise ValueError("A checked RNO teacher registration is unavailable")
    output = pilot / "reauthor" / "chat-infra-rno-v1"
    if resize:
        cohorts, previous = resume_plan(output, runtime, sys.argv[6], permits)
        entries = previous["items"]
    else:
        cohorts, entries = asyncio.run(plan_retries(root, pilot))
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
    if not entries:
        return
    print("P1_CHAT_INFRA_QUEUED", len(entries), flush=True)
    with TemporaryDirectory(prefix="taskforge-188-chat-infra-retry-") as directory:
        asyncio.run(
            drive(
                root,
                output,
                cohorts,
                Path(directory),
                "chat",
                False,
                False,
                None,
                True,
                stage="p1",
                wave=WAVE,
                quality_checks=True,
                packet_judge=True,
                shared_phase_slots=permits,
                preserve_driver_index=resize,
                shared_teacher_routes=RNO_ROUTES,
                shared_teacher_tasks=roots,
                daytona_api_key_env="DAYTONA_RL_API_KEY",
            )
        )
    outcomes, bands = record_reauthored_outcomes(output, WAVE, cohorts, entries)
    write(output / "receipt.json", {**metadata, "outcomes": outcomes, "accepted_bands": bands})
    print("P1_CHAT_INFRA_RESULT", json.dumps({"outcomes": outcomes, "bands": bands}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
