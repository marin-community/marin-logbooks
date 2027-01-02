# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay exact authoring checkpoints held for an unfinished adversary report."""

import argparse
import asyncio
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from p0_driver import drive
from p1_decon import read, write
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key

FAMILY = "supergpqa-2500"
WAVE = "v11-refill-1405"
REPLAY_FAMILIES = (
    FAMILY, "facts-grounding-v2", "gpqa-diamond", "frontierscience-olympiad", "frontierscience-research",
    "livecodebench",
)


def choose_held(run, groups, *, one_per_cohort, excluded, reason_text="grade kept repeating after feedback"):
    selected = []
    for index, ((family, role, _), proposals) in enumerate(groups.items(), 1):
        cohort = f"{family}-{role}-{index:02d}"
        name = f"{WAVE}-{cohort}"
        manifest = read(run / "driver-inputs" / name / "sample.json")["sample"]
        if [entry["proposal"] for entry in manifest] != proposals:
            raise ValueError("The writer cohort no longer matches its screened proposals")
        for entry in manifest:
            path = run / name / str(input_key(entry["proposal"])) / "workpiece.json"
            if str(path) in excluded:
                continue
            piece = WORKPIECE.validate_json(path.read_bytes())
            if piece.terminal != "held" or piece.submission is None:
                continue
            validation = piece.evidence_for(piece.submission)
            if validation is None or not any(
                reason_text in reason
                for result in validation.adversary for reason in result.reasons
            ):
                continue
            selected.append({
                "cohort": cohort, "rank": entry["rank"], "workpiece": str(path),
                "original_digest": piece.submission.digest,
            })
            if one_per_cohort:
                break
    if one_per_cohort and len(selected) != 2:
        raise ValueError("Expected a held role-paired SuperGPQA canary")
    return selected


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("--family", choices=REPLAY_FAMILIES, default=FAMILY)
    parser.add_argument("--scale-iteration", type=int, default=6)
    parser.add_argument("--canary-iteration", type=int)
    parser.add_argument("--remaining", action="store_true")
    parser.add_argument("--score-format-hold", action="store_true")
    args = parser.parse_args()
    root, runtime = args.root, args.runtime
    measured_pair = args.family == FAMILY and args.scale_iteration == 6 and args.canary_iteration is None
    if args.remaining and not measured_pair:
        parser.error("Only the original role-paired canary has a remaining replay")
    if args.score_format_hold and args.family != "frontierscience-research":
        parser.error("The structured score recovery applies to the Research checklist")
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Adversary replay requires the approved P1 launch packet")
    wave = (
        f"{args.family}-r{args.canary_iteration}"
        if args.canary_iteration is not None
        else f"{args.family}-scale-r{args.scale_iteration}"
    )
    run = pilot / "reauthor/refill-1405" / wave
    writer = read(run / "writer" / args.family / "sample.json")["sample"]
    groups = {
        (args.family, role, None): [row["proposal"] for row in writer[index::2]]
        for index, role in enumerate(("deepseek", "mistral"))
        if writer[index::2]
    }
    prefix = "supergpqa-r6" if measured_pair else (
        wave if args.canary_iteration is not None else f"{args.family}-r{args.scale_iteration}"
    )
    evidence = pilot / "protocol/adversary-report-canary" / f"{prefix}-{runtime[:12]}"
    excluded = set()
    if args.remaining:
        pair = read(evidence / "outcomes.json")
        if pair["runtime"] != runtime or pair["packet_sha256"] != FINAL_PACKET_SHA:
            raise ValueError("Remaining checkpoints require the measured role-paired replay")
        excluded = {row["workpiece"] for row in pair["items"]}
        evidence = evidence.parent / f"{evidence.name}-remaining"
    plan = evidence / "preflight.json"
    pins = {"runtime": runtime, "packet_sha256": FINAL_PACKET_SHA}
    if plan.exists():
        frozen = read(plan)
        if any(frozen[key] != value for key, value in pins.items()):
            raise ValueError("Cannot change the pinned adversary replay")
        selected = frozen["items"]
    else:
        selected = choose_held(
            run, groups, one_per_cohort=measured_pair and not args.remaining, excluded=excluded,
            reason_text="no valid SCORE" if args.score_format_hold else "grade kept repeating after feedback",
        )
        write(plan, {**pins, "items": selected})

    async def replay(cohort, entries, workdir):
        await drive(
            root, run, groups, workdir, "chat", False, True, cohort, True,
            stage="p1", wave=WAVE, chat_concurrency=1, quality_checks=True,
            preserve_driver_index=True, ranks=tuple(entry["rank"] for entry in entries),
            packet_judge=True, together_teachers=True,
            shared_phase_slots=1, max_modify_rounds=0,
            allowed_verifier_modes=("math", "numeric") if args.family == "frontierscience-olympiad" else None,
        )

    cohorts = defaultdict(list)
    for entry in selected:
        cohorts[entry["cohort"]].append(entry)
    with TemporaryDirectory(prefix="adversary-report-") as directory:
        for cohort in cohorts:
            (Path(directory) / cohort).mkdir()
        await asyncio.gather(
            *(replay(cohort, entries, Path(directory) / cohort) for cohort, entries in cohorts.items())
        )
    outcomes = []
    for entry in selected:
        piece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        outcomes.append({
            **entry,
            "terminal": piece.terminal,
            "final_digest": piece.submission.digest if piece.submission else None,
        })
    write(evidence / "outcomes.json", {**pins, "items": outcomes})
    print(
        "P1_ADVERSARY_REPORT_CANARY",
        [(item["terminal"], item["original_digest"] == item["final_digest"]) for item in outcomes],
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
