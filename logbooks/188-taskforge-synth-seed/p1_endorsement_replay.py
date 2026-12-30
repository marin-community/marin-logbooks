# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Revalidate frozen proof and research items with explicit endorsement."""

import argparse
import asyncio
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive
from p1_grader_audit import current_workpiece
from p1_math_oracle_repair import readout
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.model.controls import CONTROLS
from taskforge.stages.quality_contract import prepare_proof_draft, prepare_research_draft

PROFILES = {"imo-proofbench": prepare_proof_draft, "frontierscience-research": prepare_research_draft}


def stage(root: StoragePath, output: StoragePath):
    """Prepare changed grader contracts from immutable V5 entries."""
    index = json.loads((root / "p1/human-audit/review-unblinding-key-v5.json").read_bytes())
    entries = []
    groups = defaultdict(list)
    for entry in index.values():
        family = entry["family"]
        if family not in PROFILES:
            continue
        piece = current_workpiece(entry)
        submission = piece.submission
        task = PROFILES[family](submission.task)
        if task == submission.task:
            raise ValueError(f"Expected a revised endorsement contract for {family}")
        folder = output / "repair-inputs" / family
        path = folder / (submission.digest + TASK_SUFFIX)
        path.write_text(task.model_dump_json())
        (folder / (submission.digest + CONTROLS_SUFFIX)).write_bytes(CONTROLS.dump_json(submission.controls))
        groups[family, entry["author_role"], None].append(str(path))
        entries.append({**entry, "input": str(path)})
    if not entries or len(entries) != len({row["input"] for row in entries}):
        raise ValueError("Endorsement replay requires distinct V5 tasks")
    (output / "repair-plan.json").write_text(json.dumps(entries, sort_keys=True))
    print("P1_RESEARCH_PROOF_ENDORSEMENT_PLAN", dict(Counter(row["family"] for row in entries)), flush=True)
    return entries, groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("wave")
    parser.add_argument("--resume-held", action="store_true", help="Resume the original replay checkpoints")
    parser.add_argument("--cohort", help="Resume one registered family and teacher cohort")
    parser.add_argument("--chat-concurrency", type=int, default=8)
    args = parser.parse_args()
    if args.chat_concurrency < 1 or (args.cohort and not args.resume_held):
        parser.error("Use positive concurrency and scope to a cohort only when resuming")
    entries, groups = stage(args.root, args.output)
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory() as work:
        asyncio.run(
            drive(
                args.root,
                args.output,
                groups,
                Path(work),
                "chat",
                False,
                args.resume_held,
                args.cohort,
                False,
                stage="p1",
                wave=args.wave,
                chat_concurrency=args.chat_concurrency,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=True,
                preserve_driver_index=args.resume_held,
                max_modify_rounds=0,
            )
        )
    readout(args.output, args.wave, groups, entries)


if __name__ == "__main__":
    main()
