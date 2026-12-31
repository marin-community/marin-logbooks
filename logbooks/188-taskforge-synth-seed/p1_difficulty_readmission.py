# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-admit exact, validated P1 submissions whose sole rejection was their band."""

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from p1_decon import read, write
from p1_driver import AGENTIC, CHAT
from p1_grader_probes import checked_controls
from p1_monitor import snapshot
from p1_readjudicate import adjudication_band
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome
from taskcompendium.models import VerifyitGrader
from taskforge.driver import WORKPIECE, publish, write_receipt
from taskforge.effects.events import StageCompleted
from taskforge.effects.log import JsonlSink, Record, Status
from taskforge.model.controls import ControlKind
from taskforge.model.review import Abandon, Accept, BandOutcome, Decision, Incomplete, Reject
from taskforge.model.stage import Stage
from taskforge.model.workpiece import Terminal, Workpiece
from taskforge.stages.rules import HARDENING_FINDING, assess, measure_difficulty, passed
from verifyit.spec import MODE_DESCRIPTORS

ELIGIBLE_STATUSES = {"rejected", "abandoned", "held"}
BAND_REASON = re.compile(
    r"(?:\d+ of \d+ trials solved: )?(?:difficulty band: )?too[_ ](?:easy|hard)"
    rf"(?:\. {re.escape(HARDENING_FINDING.casefold())} this is the one hardening attempt\.)?\.?$"
)
BUDGET_REASON = re.compile(r"budget\.max_modify_rounds exhausted after \d+ modify rounds")
READMISSION_REASON = "Re-admitted under USER-1355-difficulty after reviewing the existing validity evidence."


def band_only(decision: Decision) -> bool:
    if not isinstance(decision, (Abandon, Incomplete, Reject)):
        return False
    reasons = [reason.strip().casefold() for reason in decision.reasons]
    if isinstance(decision, Abandon) and reasons and BUDGET_REASON.fullmatch(reasons[0]):
        reasons.pop(0)
    return bool(reasons) and all(BAND_REASON.fullmatch(reason) for reason in reasons)


def readmit(piece: Workpiece, family: str) -> Workpiece | None:
    """Use a tested reference and a complete, passing control set for the same digest."""
    submission = piece.submission
    if (
        piece.terminal not in ELIGIBLE_STATUSES
        or not piece.decisions
        or not band_only(piece.decisions[-1])
        or submission is None
        or not isinstance(submission.task.grader, VerifyitGrader)
        or submission.task.grader.mode not in MODE_DESCRIPTORS
    ):
        return None
    evidence = piece.evidence_for(submission)
    band = adjudication_band()
    if family in {"gpqa-diamond", "longbench-v2"}:
        band = replace(band, low=0.5)
    if evidence is None:
        return None
    validity = assess(evidence, band)
    if not isinstance(validity, Accept):
        return None
    try:
        checked_controls(piece, {"final_digest": submission.digest})
    except ValueError:
        return None
    if {control.index for control in evidence.controls} != set(range(len(submission.controls))):
        return None
    if not all(control.grade is not None and control.grade.status is Outcome.GRADED for control in evidence.controls):
        return None
    if not any(
        control.grade is not None
        and passed(control.grade)
        and submission.controls[control.index].kind is ControlKind.POSITIVE
        for control in evidence.controls
    ):
        return None
    if any(
        trial.grade is not None
        and trial.grade.status in {Outcome.INVALID_TASK, Outcome.INFRA_ERROR, Outcome.UNAVAILABLE}
        for trial in evidence.solver
    ):
        return None
    difficulty = evidence.difficulty or measure_difficulty(evidence.solver, band)
    if difficulty is None or difficulty.band not in {BandOutcome.TOO_EASY, BandOutcome.TOO_HARD}:
        return None
    accepted = Accept(difficulty.band, (*validity.reasons, READMISSION_REASON))
    updated = replace(evidence, difficulty=difficulty)
    return piece.with_(
        evidence=tuple(updated if item is evidence else item for item in piece.evidence),
        decisions=(*piece.decisions, accepted),
    ).with_acceptance(accepted)


async def publish_acceptance(folder: StoragePath, piece: Workpiece) -> None:
    """Append a review outcome and publish the workpiece through Taskforge's checkpoint writer."""
    remote = JsonlSink(str(folder / "events.jsonl"))
    old_events = remote.read_bytes()
    last = json.loads(old_events.splitlines()[-1])["sequence"]
    stamp = StageCompleted(Stage.REVIEW, "user-1355-difficulty", "Readmitted", piece.round, Terminal.ACCEPTED)
    with TemporaryDirectory(prefix="p1-band-readmission-") as scratch:
        work = Path(scratch)
        event_path = work / "events.jsonl"
        event_path.write_bytes(old_events)
        await JsonlSink(str(event_path)).write((Record(last + 1, time.time(), stamp),))
        (work / "workpiece.json").write_bytes(WORKPIECE.dump_json(piece))
        write_receipt(work / "status.json", Status(Stage.REVIEW, piece.round, Terminal.ACCEPTED), piece)
        publish(work, str(folder))


async def audit_statuses(paths: list[StoragePath], *, apply: bool) -> tuple[list[dict], Counter]:
    """Check only terminal records, with exact receipt and decision matching."""
    counters = Counter()
    accepted = []
    for status_path in paths:
        status = read(status_path)
        terminal = status.get("terminal")
        if terminal == "accepted":
            counters["already_accepted"] += 1
        if terminal not in ELIGIBLE_STATUSES:
            continue
        folder = status_path.parent
        raw = (folder / "workpiece.json").read_bytes()
        # Most declined items do not mention a band. Avoid decoding their transcripts.
        if not re.search(rb"too[_ ](?:easy|hard)", raw, re.I):
            counters["examined_non_band"] += 1
            continue
        piece = WORKPIECE.validate_json(raw)
        if piece.terminal == Terminal.ACCEPTED and piece.decisions[-1].reasons[-1:] == (READMISSION_REASON,):
            if apply:
                await publish_acceptance(folder, piece)
            counters["recovered_receipt"] += 1
            continue
        if piece.terminal != status["terminal"]:
            raise ValueError("A checkpoint changed during the readmission audit")
        if not piece.decisions or not band_only(piece.decisions[-1]):
            counters["examined_non_band"] += 1
            continue
        verified = readmit(piece, folder.parent.name)
        if verified is None:
            counters["band_reason_without_verified_evidence"] += 1
            continue
        if apply:
            await publish_acceptance(folder, verified)
        assert verified.submission is not None and verified.difficulty is not None
        accepted.append(
            {
                "checkpoint": str(folder),
                "digest": verified.submission.digest,
                "prior_terminal": status["terminal"],
                "band": verified.difficulty.band.name,
                "counterpart_pass_rate": verified.difficulty.counterpart_pass_rate,
            }
        )
    return accepted, counters


async def run(root: StoragePath, *, apply: bool, legacy: bool) -> None:
    """Compare both P1 phases using their stored receipts before any author restarts."""
    report = {}
    for phase in ("agentic", "chat"):
        runs = root / (f"{phase}-v1" if legacy else f"fresh-v11/{phase}")
        before = snapshot(root, phase, {}, runs=runs)
        accepted, counters = await audit_statuses(sorted((runs / "*/*/*/status.json").glob(), key=str), apply=apply)
        after = snapshot(root, phase, {}, runs=runs)
        report[phase] = {"before": before, "after": after, "readmitted": accepted, "audit": dict(counters)}
    if apply:
        name = "legacy" if legacy else "fresh-v11"
        write(root / f"fresh-v11/protocol/band-readmission-{name}.json", report)
    for phase, result in report.items():
        print(
            "P1_BAND_READMISSION",
            phase,
            json.dumps({**result, "readmitted": len(result["readmitted"])}, sort_keys=True),
            flush=True,
        )


async def archive(root: StoragePath, *, apply: bool) -> None:
    """Check prior repair cohorts outside the two canonical and fresh launch trees."""
    phases = {"agentic": [], "chat": []}
    for path in (root / "**/status.json").glob():
        relative = str(path).removeprefix(f"{root}/")
        if relative.split("/", 1)[0] in {"agentic-v1", "chat-v1", "fresh-v11"}:
            continue
        family = path.parent.parent.name
        if family in AGENTIC:
            phases["agentic"].append(path)
        elif family in CHAT:
            phases["chat"].append(path)
    report = {}
    for phase, paths in phases.items():
        accepted, counters = await audit_statuses(sorted(paths, key=str), apply=apply)
        report[phase] = {"audit": dict(counters), "checkpoints": len(paths), "readmitted": accepted}
        print(
            "P1_BAND_ARCHIVE",
            phase,
            json.dumps({**report[phase], "readmitted": len(accepted)}, sort_keys=True),
            flush=True,
        )
    if apply:
        write(root / "fresh-v11/protocol/band-readmission-archive.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("--apply", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--legacy", action="store_true")
    scope.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if args.archive:
        asyncio.run(archive(args.p1, apply=args.apply))
    else:
        asyncio.run(run(args.p1, apply=args.apply, legacy=args.legacy))


if __name__ == "__main__":
    main()
