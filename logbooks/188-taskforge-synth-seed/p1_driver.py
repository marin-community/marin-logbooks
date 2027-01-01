# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES, ALL_FAMILIES, CHAT_FAMILIES
from p0_driver import drive, setup_pi
from p1_screened_status import screened_slots
from p1_seeds import family_quality_inputs
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskforge.cohort_quality import FAMILY_POLICIES
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.report import quality_report

AGENTIC = ("tb2", "ot-tblite")
CHAT = tuple(family.name for family in CHAT_FAMILIES)
COUNT = 50


def write_adversary_policy(root):
    receipt = {
        "bypass_families": sorted(ADVERSARY_BYPASS_FAMILIES),
        "scoring": {family.name: family.scoring for family in ALL_FAMILIES},
        "setting": {"adversary.roster": []},
    }
    (root / "p1/adversary-policy-v1.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))


def validate_prebuilt_inputs(
    root: StoragePath,
    output: StoragePath,
    wave: str,
    family: str,
    inputs: list[dict],
    *,
    chat_concurrency: int = 12,
    resume_held: bool = False,
    hosted_teachers: bool = False,
    shared_teacher_routes: tuple[str, str] | None = None,
    shared_phase_slots: int | None = None,
    phase: str = "chat",
    daytona_api_key_env: str | None = None,
    shared_teacher_tasks: tuple[str, str] | None = None,
    preserve_driver_index: bool = False,
) -> tuple[list[tuple[dict, TaskSpec]], Counter[str]]:
    """Run normal P1 validation and retain the original proposal for each built task."""
    by_input = {entry["input"]: entry for entry in inputs}
    if not inputs or len(by_input) != len(inputs):
        raise ValueError("A prebuilt validation wave needs distinct task inputs")
    cohorts = defaultdict(list)
    for row in inputs:
        cohorts[family, row["author_role"], row["solver_image"]].append(row["input"])
    isolated = shared_phase_slots is not None
    together = isolated and shared_teacher_routes is None
    if isolated and hosted_teachers:
        raise ValueError("An isolated prebuilt run uses only pinned teachers")
    if not isolated:
        os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix=f"taskforge-188-{family}-") as directory:
        work = Path(directory)
        if not isolated and any(image for _, _, image in cohorts):
            setup_pi(work)
        asyncio.run(
            drive(
                root,
                output,
                cohorts,
                work,
                phase,
                False,
                resume_held,
                None,
                isolated,
                stage="p1",
                wave=wave,
                chat_concurrency=chat_concurrency,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=True,
                preserve_driver_index=preserve_driver_index or resume_held,
                max_modify_rounds=0,
                hosted_teachers=hosted_teachers,
                shared_teacher_routes=shared_teacher_routes,
                packet_judge=isolated,
                together_teachers=together,
                shared_phase_slots=shared_phase_slots,
                daytona_api_key_env=daytona_api_key_env,
                shared_teacher_tasks=shared_teacher_tasks,
            )
        )
    entries, outcomes = [], Counter()
    for index, ((family, role, _), paths) in enumerate(cohorts.items(), 1):
        cohort = output / f"{wave}-{family}-{role}-{index:02d}"
        for uri in paths:
            path = cohort / str(input_key(uri)) / "workpiece.json"
            piece = WORKPIECE.validate_json(path.read_bytes())
            outcomes[str(piece.terminal)] += 1
            if piece.terminal is Terminal.ACCEPTED:
                if piece.submission is None:
                    raise ValueError("A prebuilt accept must retain a submission")
                entry = {
                    "proposal": by_input[uri]["proposal"],
                    "workpiece": str(path),
                    "author_role": role,
                    "family": family,
                    "final_digest": piece.submission.digest,
                }
                entries.append((entry, piece.submission.task))
    return entries, outcomes


def groups(
    root,
    phase,
    families,
    *,
    qualified_proposals=None,
    count=COUNT,
    offset=0,
    skip_accepted: frozenset[str] = frozenset(),
):
    cohorts = defaultdict(list)
    quality_policies = []
    planned = set()
    for family in families:
        if qualified_proposals is not None:
            samples = (qualified_proposals / family,)
        elif phase == "agentic":
            samples = (root / "p1/agentic-seeds-v1" / family,)
        else:
            samples = (
                root / "p1/chat-final-v1" / family,
                root / "p1/chat-specialized-v1" / family,
                root / "p1/chat-supplement-v2" / family,
                root / "p1/chat-supplement-v1" / family,
                root / "p1/chat-briefs-v1" / family,
            )
        path = next((sample / "sample.json" for sample in samples if (sample / "sample.json").exists()), None)
        if path is None:
            raise ValueError(f"No admitted P1 manifest for {family}")
        selection = json.loads(path.read_text())
        primary = selection["sample"]
        admitted = primary + selection.get("reserve", [])
        rows = (admitted if offset else primary)[: offset + count]
        if len(rows) < offset + count or len({row["proposal"] for row in admitted}) != len(admitted):
            raise ValueError(f"P1 {family} needs {count} distinct admitted proposals at offset {offset}")
        if qualified_proposals is not None and (
            any(not row.get("seed_qualification") or not row.get("seed_id") for row in admitted)
            or len({row["seed_id"] for row in admitted}) != len(admitted)
        ):
            raise ValueError(f"P1 {family} repair inputs must identify distinct qualified seeds")
        rows = rows[offset:]
        planned.update(row["proposal"] for row in rows)
        pending = [(rank, row) for rank, row in enumerate(rows, offset) if row["proposal"] not in skip_accepted]
        if qualified_proposals is not None and pending:
            quality_policies.append(family_quality_inputs(family, [row for _, row in pending]))
        for rank, row in pending:
            image = row.get("solver_image")
            if phase == "agentic":
                resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources") / "seed/env.json"
                image = json.loads(resource.read_text())["docker_image"]
            role = "deepseek" if rank % 2 == 0 else "mistral"
            cohorts[family, role, image].append(row["proposal"])
    if skip_accepted - planned:
        raise ValueError("Accepted proposals do not match the original repair inputs")
    return cohorts, tuple(quality_policies)


def active_cohorts(output, wave, cohorts):
    """Keep cohort numbering when a screened replacement owns the original slots."""
    quarantine = screened_slots(output)
    if not quarantine:
        return cohorts
    active = {}
    for index, ((family, role, image), proposals) in enumerate(cohorts.items(), 1):
        base = output / f"{wave}-{family}-{role}-{index:02d}"
        replaced = [str(base / str(input_key(uri)) / "status.json") in quarantine for uri in proposals]
        if any(replaced) and not all(replaced):
            raise ValueError("Screened replacement must cover the complete original cohort")
        active[family, role, image] = [] if all(replaced) else proposals
    return active


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", choices=("agentic", "chat"), required=True)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume-held", action="store_true", help="Resume the original cohort checkpoints")
    teachers = parser.add_mutually_exclusive_group()
    teachers.add_argument("--hosted-teachers", action="store_true")
    teachers.add_argument("--together-teachers", action="store_true")
    teachers.add_argument("--shared-teacher-routes", nargs=2, metavar=("DEEPSEEK", "MISTRAL"))
    parser.add_argument(
        "--packet-judge", action="store_true", help="Use the reviewed VerifyIt judge pin and quality checks"
    )
    parser.add_argument("--chat-concurrency", type=int, default=12)
    parser.add_argument("--shared-phase-slots", type=int)
    parser.add_argument("--qualified-proposals", type=StoragePath)
    parser.add_argument("--skip-accepted-index", type=StoragePath, help="Keep accepted tasks from a completed wave")
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--offset", type=int, default=0, help="Start at this position in the qualified proposal list")
    parser.add_argument("--wave", help="Unique label for a subset of the phase families")
    args = parser.parse_args()
    if args.together_teachers and not args.packet_judge:
        parser.error("Together teachers require the pinned packet judge")
    if args.chat_concurrency < 1:
        parser.error("Chat concurrency must be positive")
    if args.resume_held and (args.prepare or not args.wave):
        parser.error("Checkpoint recovery requires the original wave name and a runnable phase")
    root = StoragePath(args.root)
    expected = AGENTIC if args.phase == "agentic" else CHAT
    families = tuple(args.families) if args.families else expected
    if len(set(families)) != len(families) or set(families) - set(expected):
        parser.error("Use distinct eligible family names")
    if args.families and (not args.wave or not re.fullmatch(r"[a-z0-9-]+", args.wave)):
        parser.error("A family subset needs a distinct lower-case --wave label")
    if not 1 <= args.count <= COUNT or (args.count != COUNT and args.qualified_proposals is None):
        parser.error("A reduced canary count requires a qualified proposal manifest")
    if args.qualified_proposals is not None and not args.wave:
        parser.error("A repair wave needs a distinct --wave name")
    if args.skip_accepted_index and (args.qualified_proposals is None or args.count != COUNT or args.offset):
        parser.error("Retrying a completed wave requires its original qualified proposals")
    if args.offset < 0 or (args.offset and args.qualified_proposals is None):
        parser.error("A nonzero proposal offset requires a qualified proposal manifest")
    excluded = (
        frozenset(
            row["proposal"] for row in json.loads(args.skip_accepted_index.read_bytes()) if row["family"] in families
        )
        if args.skip_accepted_index
        else frozenset()
    )
    cohorts, policies = groups(
        root,
        args.phase,
        families,
        qualified_proposals=args.qualified_proposals,
        count=args.count,
        offset=args.offset,
        skip_accepted=excluded,
    )
    if not cohorts:
        print("P1_REPAIR_ALREADY_ACCEPTED", ",".join(families), flush=True)
        return
    output = StoragePath(args.output)
    if args.resume_held:
        cohorts = active_cohorts(output, args.wave, cohorts)
    manifest = output / f"quality/{args.wave}/seed-manifest.json" if policies else None
    if manifest is not None:
        manifest.write_bytes(FAMILY_POLICIES.dump_json(policies, indent=2))
    write_adversary_policy(root)
    with TemporaryDirectory(prefix="taskforge-188-p1-") as directory:
        work = Path(directory)
        if any(image for _, _, image in cohorts) and not args.prepare and not args.together_teachers:
            setup_pi(work)
        if not args.together_teachers:
            os.environ["GLM_RELAY_JOB"] = (
                args.shared_teacher_routes[0] if args.shared_teacher_routes else "/serve/teacher-deepseek-west-188"
            )
        asyncio.run(
            drive(
                root,
                output,
                cohorts,
                work,
                args.phase,
                args.prepare,
                args.resume_held,
                None,
                False,
                stage="p1",
                wave=args.wave,
                chat_concurrency=args.chat_concurrency,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=args.qualified_proposals is not None or args.packet_judge,
                hosted_teachers=args.hosted_teachers,
                shared_teacher_routes=tuple(args.shared_teacher_routes) if args.shared_teacher_routes else None,
                packet_judge=args.packet_judge,
                together_teachers=args.together_teachers,
                shared_phase_slots=args.shared_phase_slots,
                preserve_driver_index=args.resume_held,
            )
        )
    if manifest is not None and not args.prepare:
        (manifest.parent / "family-report.json").write_bytes(asyncio.run(quality_report(str(output), str(manifest))))


if __name__ == "__main__":
    main()
