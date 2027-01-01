# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the P1 release worklist and blinded human-review inputs."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path

from p1_monitor import snapshot
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE, Terminal

AUDIT_COUNT = 10
RUBRIC = Path(__file__).with_name("REVIEWER-RUBRIC.md")
REVIEW_COLUMNS = (
    "audit_id",
    "well_posed",
    "reference_correct",
    "grader_robust",
    "no_answer_leak",
    "capability_fit",
    "difficulty_guess",
    "verdict",
    "reason",
)


def write(path, record):
    path.write_text(json.dumps(record, sort_keys=True, indent=2))


def publish_review_sheet(folder, audit_ids):
    path = folder / "REVIEW-SHEET.csv"
    if path.exists():
        return
    with StringIO() as sheet:
        writer = csv.DictWriter(sheet, fieldnames=REVIEW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({"audit_id": identity} for identity in sorted(audit_ids))
        path.write_text(sheet.getvalue())


def publish_packets(root, cohort, accepted, rubric):
    audit_key = {}
    counts = {}
    for family, pairs in sorted(accepted.items()):
        review = random.Random(f"188:{cohort}:{family}").sample(pairs, min(AUDIT_COUNT, len(pairs)))
        counts[family] = len(review)
        folder = root / family
        audit_ids = []
        for task, entry in review:
            blind = sha256(f"{cohort}:{entry['final_digest']}".encode()).hexdigest()[:16]
            task = {field: value for field, value in task.items() if field not in {"id", "source", "labels"}}
            write(folder / f"{blind}.json", {"audit_id": blind, "task": task})
            audit_key[blind] = entry
            audit_ids.append(blind)
        (folder / "REVIEWER-RUBRIC.md").write_text(rubric)
        publish_review_sheet(folder, audit_ids)
    return audit_key, counts


def apply_replays(receipts, original):
    effective = original.copy()
    accepted = {}
    seen = set()
    for receipt in receipts:
        path = StoragePath(receipt)
        batch = path.parent.name
        if batch in accepted:
            raise ValueError(f"Duplicate replay batch {batch}")
        families = defaultdict(list)
        accepted[batch] = families
        for entry in json.loads(path.read_text())["tasks"]:
            proposal = entry["proposal"]
            if original.get(proposal, (None, None))[0] != entry["original_terminal"] or proposal in seen:
                raise ValueError(f"Replay must match one original terminal slot: {proposal}")
            seen.add(proposal)
            band = (entry["difficulty"] or {}).get("band", "UNMEASURED")
            effective[proposal] = entry["terminal"], band
            if entry["terminal"] != Terminal.ACCEPTED:
                continue
            workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
            if (
                workpiece.terminal is not Terminal.ACCEPTED
                or workpiece.submission is None
                or workpiece.submission.digest != entry["final_digest"]
            ):
                raise ValueError(f"Replay receipt does not match its final submission: {proposal}")
            fields = ("workpiece", "final_digest", "family", "proposal", "author_role", "original_workpiece")
            families[entry["family"]].append(
                (
                    workpiece.submission.task.model_dump(mode="json"),
                    {field: entry[field] for field in fields},
                )
            )
    return accepted, effective


def too_easy_signal(bands: dict[str, int]) -> bool:
    measured = sum(bands.get(name, 0) for name in ("TOO_EASY", "IN_BAND", "TOO_HARD"))
    return 2 * bands.get("TOO_EASY", 0) > measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--phase", choices=("agentic", "chat"), required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument(
        "--ready-only", action="store_true", help="Prepare packets for families whose 50 slots are terminal"
    )
    parser.add_argument("--replay-receipt", action="append", default=[], help="Re-adjudication receipt to reconcile")
    parser.add_argument("--cohort-prefix", help="Read the driver indices for one named wave")
    parser.add_argument("--automation-only", action="store_true", help="Publish the index without human-review packets")
    parser.add_argument("--snapshot-output", type=StoragePath, help="Freeze a partial automated index for screening")
    args = parser.parse_args()
    if args.automation_only and (args.replay_receipt or args.ready_only):
        parser.error("The automation-only index requires a completed original wave")
    root, runs = StoragePath(args.root), StoragePath(args.runs)
    if args.snapshot_output is not None and (
        not args.automation_only or args.snapshot_output == runs / "pre-release"
    ):
        parser.error("A partial snapshot needs a separate automation-only output")
    outcomes = Counter()
    accepted = defaultdict(list)
    scheduled = Counter()
    terminal_by_family = Counter()
    outcomes_by_family = defaultdict(Counter)
    accepted_difficulty = defaultdict(Counter)
    before_hardening = defaultdict(Counter)
    hardening_rounds = Counter()
    indexed = set()
    original = {}
    terminals = {}
    snapshot(root, args.phase, terminals, runs=runs, target=args.expected)
    replacements = effective_slots(runs)
    for index in sorted((root / f"p1/driver-inputs/{args.phase}/*/sample.json").glob(), key=str):
        cohort = index.parent.name
        if args.cohort_prefix and not cohort.startswith(args.cohort_prefix + "-"):
            continue
        role = "deepseek" if "-deepseek-" in cohort else "mistral"
        for row in json.loads(index.read_text())["sample"]:
            uri = row["proposal"]
            if uri in indexed:
                raise ValueError(f"Duplicate scheduled input: {uri}")
            indexed.add(uri)
            key = input_key(uri)
            family = key.parts[0]
            scheduled[family] += 1
            folder = runs / cohort / str(key)
            terminal = terminals.get(str(folder / "status.json"))
            if terminal is None:
                outcomes["nonterminal"] += 1
                outcomes_by_family[family]["nonterminal"] += 1
                continue
            outcomes[terminal[0]] += 1
            outcomes_by_family[family][terminal[0]] += 1
            terminal_by_family[family] += 1
            original[uri] = terminal
            if terminal[0] != Terminal.ACCEPTED:
                continue
            accepted_difficulty[family][terminal[1]] += 1
            replacement = replacements.get(str(folder / "status.json"))
            path = StoragePath(replacement["replacement_workpiece"]) if replacement else folder / "workpiece.json"
            workpiece = WORKPIECE.validate_json(path.read_bytes())
            if workpiece.terminal is not Terminal.ACCEPTED:
                continue
            if workpiece.submission is None:
                raise ValueError(f"Accepted task has no final submission: {path}")
            if replacement:
                checked = json.loads(StoragePath(replacement["replacement_status"]).read_text())
                if checked["final_digest"] != workpiece.submission.digest:
                    raise ValueError(f"Screened acceptance receipt differs from its workpiece: {path}")
            before = workpiece.pre_hardening_difficulty or workpiece.difficulty
            before_hardening[family][before.band.name if before else "UNMEASURED"] += 1
            hardening_rounds[family] += workpiece.hardening_rounds
            task = workpiece.submission.task.model_dump(mode="json")
            accepted[family].append(
                (
                    task,
                    {
                        "workpiece": str(path),
                        "final_digest": workpiece.submission.digest,
                        "family": family,
                        "proposal": replacement["replacement_proposal"] if replacement else uri,
                        "author_role": role,
                        **({"original_proposal": uri} if replacement else {}),
                    },
                )
            )
    if not args.ready_only and (
        len(indexed) != args.expected or (args.snapshot_output is None and outcomes["nonterminal"])
    ):
        raise ValueError(f"Audit expects {args.expected} completed slots; {len(indexed)} scheduled, {outcomes}")
    if args.automation_only:
        outcome = {
            "phase": args.phase,
            "outcomes": outcomes,
            "outcomes_by_family": outcomes_by_family,
            "accepted_difficulty_by_family": accepted_difficulty,
            "pre_hardening_difficulty_by_family": before_hardening,
            "hardening_rounds_by_family": hardening_rounds,
            "seed_selection_alarm_by_family": {
                family: too_easy_signal(bands) for family, bands in accepted_difficulty.items()
            },
        }
        release = [entry for pairs in accepted.values() for _, entry in pairs]
        if len(release) != outcomes["accepted"]:
            raise ValueError("Accepted index differs from the terminal receipts")
        output = args.snapshot_output or runs / "pre-release"
        artifacts = {"accepted-index.json": release, "outcomes.json": outcome}
        if args.snapshot_output is not None and any(
            (output / name).exists() and json.loads((output / name).read_text()) != value
            for name, value in artifacts.items()
        ):
            raise ValueError("A partial index snapshot is immutable")
        for name, value in artifacts.items():
            write(output / name, value)
        print("P1_AUTOMATION_OUTCOMES", json.dumps(outcome, sort_keys=True), flush=True)
        return
    ready = {family for family, count in scheduled.items() if count == terminal_by_family[family] == 50}
    rubric = RUBRIC.read_text()
    (root / "p1/human-audit/REVIEWER-RUBRIC.md").write_text(rubric)
    original_ready = {family: accepted[family] for family in sorted(ready)}
    audit_key, audit_counts = publish_packets(runs / "human-audit", args.phase, original_ready, rubric)
    release = [entry for pairs in original_ready.values() for _, entry in pairs]
    receipt = {"phase": args.phase, "outcomes": outcomes, "audit_sample_counts": audit_counts}
    if args.replay_receipt:
        replayed, effective = apply_replays(args.replay_receipt, original)
        replay_counts = {}
        for batch, families in sorted(replayed.items()):
            replay_key, replay_counts[batch] = publish_packets(
                runs / "human-audit-readjudicated" / batch, f"chat-readjudicated:{batch}", families, rubric
            )
            write(runs / "pre-release" / f"audit-key-readjudicated-{batch}.json", replay_key)
        effective_outcomes = Counter(outcome for outcome, _ in effective.values())
        if outcomes["nonterminal"]:
            effective_outcomes["nonterminal"] = outcomes["nonterminal"]
        receipt.update(
            {
                "reconciled_outcomes": effective_outcomes,
                "reconciled_difficulty": dict(Counter(band for _, band in effective.values())),
                "readjudicated_audit_sample_counts": replay_counts,
            }
        )
        if not args.ready_only:
            write(runs / "pre-release" / "original-accepted-index.json", release)
            release.extend(entry for families in replayed.values() for pairs in families.values() for _, entry in pairs)
    if not args.ready_only:
        write(runs / "pre-release" / "accepted-index.json", release)
    else:
        write(runs / "pre-release" / "accepted-ready-index.json", release)
    write(runs / "pre-release" / "audit-key.json", audit_key)
    write(runs / "human-audit" / "receipt.json", receipt)
    print("P1_AUDIT", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
