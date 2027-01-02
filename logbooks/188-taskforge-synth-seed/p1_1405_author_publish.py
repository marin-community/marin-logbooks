# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen final authored digests and bind passing chat tasks to open pilot slots."""

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256

from openai import AsyncOpenAI
from p1_decon import CONTROL_COUNT, compare, merge_l1, prepare, project_screened, read, write
from p1_direct_materialization import abandoned_slots, publish_acceptances, stage_native_input
from p1_grader_audit import packet_judge_connection, packet_judge_grade
from p1_grader_probes import PACKET_JUDGE_MODEL, PACKET_JUDGE_URL
from p1_longbench_blind import BLIND_SOLVE_LIMIT, SAMPLES, task_control
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_reviewed_native import solver_identity
from p1_rno_resize import wait_for_writer
from p1_round_seven import blind_admitted
from p1_screened_status import effective_slots, slot_status_paths
from p1_seed_l1 import score_l1
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.models import TaskSpec, judge_spec
from taskforge.driver import TASK_SUFFIX, WORKPIECE, difficulty_receipt, input_key, source_controls
from taskforge.model.workpiece import Submission, Terminal
from taskforge.stages.quality import canonical_reply


def authored_rows(run, family, *, allow_partial=False):
    rows = []
    manifests = {}
    native_proposals = None
    for sample in (run / "driver-inputs/*/sample.json").glob():
        for row in read(sample)["sample"]:
            registered = row["proposal"]
            path = run / sample.parent.name / str(input_key(registered)) / "workpiece.json"
            try:
                payload = path.read_bytes()
            except FileNotFoundError:
                if not allow_partial:
                    raise
                continue
            piece = WORKPIECE.validate_json(payload)
            if piece.terminal != Terminal.ACCEPTED or piece.submission is None:
                continue
            proposal = registered
            if registered.endswith(TASK_SUFFIX):
                native = StoragePath(registered)
                if family != "livecodebench" or native.parent != run / "inputs" / family:
                    raise ValueError("An early native screen needs its registered LiveCodeBench input")
                task = TaskSpec.model_validate_json(native.read_bytes())
                original = Submission(task, source_controls(registered, task), "")
                if piece.submission.digest != original.digest:
                    raise ValueError("The accepted native task differs from its staged input or controls")
                if native_proposals is None:
                    staged = read(run / "writer" / family / "rendered-sample.json")
                    native_proposals = {f"native-lcb-{item['seed_id'][:24]}": item["proposal"] for item in staged}
                    if len(native_proposals) != len(staged):
                        raise ValueError("Native LiveCodeBench task IDs must identify one qualified proposal")
                proposal = native_proposals[task.id]
            evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
            payload = evidence.read_bytes()
            seed = json.loads(payload)
            pin = seed["seed_qualification"]
            if pin["manifest"] not in manifests:
                manifests[pin["manifest"]] = {
                    item["seed_id"]: item for item in qualified_seed_rows(StoragePath(pin["manifest"]), family)
                }
            if manifests[pin["manifest"]][seed["seed_id"]]["seed_qualification"] != pin:
                raise ValueError("An authored task has changed source qualification")
            rows.append(
                {
                    "family": family,
                    "proposal": proposal,
                    "workpiece": str(path),
                    "final_digest": piece.submission.digest,
                    "seed_evidence": str(evidence),
                    "seed_sha256": sha256(payload).hexdigest(),
                }
            )
    return rows


def accepted_snapshot(
    run, family, index, *, additional_runs=(), published_digests=frozenset(), screening_digests=frozenset(),
    workpiece_slots=frozenset(),
):
    """Use an already frozen partial cohort while its writer continues producing work."""
    if index is not None and index.exists():
        rows = read(index)
        if workpiece_slots and any(StoragePath(row["workpiece"]).parent.name not in workpiece_slots for row in rows):
            raise ValueError("The frozen accepted index contains another workpiece slot")
        return rows
    excluded = published_digests | screening_digests
    return [
        row for source in (run, *additional_runs)
        for row in authored_rows(source, family, allow_partial=index is not None)
        if row["final_digest"] not in excluded
        and (not workpiece_slots or StoragePath(row["workpiece"]).parent.name in workpiece_slots)
    ]


def replayed_authored_rows(rows: list[dict], receipt: dict, runtime: str) -> list[dict]:
    """Select only accepted, unchanged submissions from the specified replay."""
    if receipt["runtime"] != runtime or receipt["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Cannot publish an authored replay on different runtime or packet pins")
    accepted = [item for item in receipt["items"] if item["terminal"] == Terminal.ACCEPTED]
    if any(not item["final_digest"] or item["original_digest"] != item["final_digest"] for item in accepted):
        raise ValueError("Accepted replay changed the original submission")
    digests = {(item["workpiece"], item["final_digest"]) for item in accepted}
    return [row for row in rows if (row["workpiece"], row["final_digest"]) in digests]


def screened_digests(output, family):
    """Skip frozen digests and completed LongBench withdrawals in a follow-up screen."""
    index = output / "accepted-index.json"
    digests = {row["final_digest"] for row in read(index) if row["family"] == family} if index.exists() else set()
    if family == "longbench-v2":
        for path in (output / "no-document/*.json").glob():
            receipt = read(path)
            if (
                receipt["submission_sha256"] == path.name.removesuffix(".json")
                and receipt["provider"] == "Together"
                and receipt["model"] == PACKET_JUDGE_MODEL
                and receipt["status"] == "graded"
                and receipt["trials"] == len(receipt["choices"]) == SAMPLES
                and all(choice in ("A", "B", "C", "D") for choice in receipt["choices"])
                and BLIND_SOLVE_LIMIT <= receipt["correct"] <= SAMPLES
            ):
                digests.add(receipt["submission_sha256"])
    return digests


def stage_authored_input(output: StoragePath, submission: Submission) -> StoragePath:
    """Stage each revision independently of the task ID chosen by the author."""
    return stage_native_input(
        output / "exact-inputs" / str(submission.digest), submission.task, submission.controls,
    )


async def judge_reference(task):
    if judge_spec(task.grader) is None:
        return []
    answer = canonical_reply(task)
    if answer is None:
        raise ValueError("An accepted judge task needs its exact canonical reply")
    connection = packet_judge_connection()
    grades = await asyncio.gather(*(packet_judge_grade(task, answer, connection) for _ in range(5)))
    return [{"status": grade.status.value, "reward": grade.reward} for grade in grades]


async def longbench_control(task, source, digest):
    async with AsyncOpenAI(base_url=PACKET_JUDGE_URL, api_key=require_secret("TOGETHER_API_KEY")) as client:
        return await task_control(client, task, source, digest)


def document_free_admission(receipt: dict, digest: str) -> bool:
    """Check that the document-free control belongs to the exact submission and protocol."""
    if (
        receipt["submission_sha256"] != digest
        or receipt["model"] != PACKET_JUDGE_MODEL
        or receipt["provider"] != "Together"
    ):
        raise ValueError("Document-free evidence differs from its digest or pinned model")
    return blind_admitted(receipt)


def longbench_screen_rows(output: StoragePath, rows: list[dict], *, measure: bool) -> list[dict]:
    """Keep only resolved, document-dependent digests before scoring the holdouts."""
    retained = []
    for row in rows:
        digest = row["final_digest"]
        path = output / "no-document" / f"{digest}.json"
        previous = StoragePath(row["no_document_control"]) if "no_document_control" in row else path
        receipt_path = path if path.exists() else previous
        receipt = read(receipt_path) if receipt_path.exists() else None
        if receipt is None or (measure and receipt["status"] == "incomplete"):
            if not measure:
                raise ValueError("LongBench digest is missing its document-free screening receipt")
            piece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
            if piece.submission is None or piece.submission.digest != digest:
                raise ValueError("Cannot replay a different LongBench digest")
            source = read(StoragePath(row["seed_evidence"]))["document"]
            receipt = asyncio.run(longbench_control(piece.submission.task, source, digest))
            write(path, receipt)
            receipt_path = path
        if document_free_admission(receipt, digest):
            retained.append({**row, "no_document_control": str(receipt_path)})
    return retained


def run_screen(stage, output, index, references, rows, l1_shards, verification_model=None):
    """Run final screening together or through existing independent L1 and L2 jobs."""
    if stage in {"all", "prepare"}:
        if index.exists() and read(index) != rows:
            raise ValueError("Cannot replace the accepted digest index of an existing screening run")
        write(index, rows)
        prepare(index, output, references)
    elif read(index) != rows:
        raise ValueError("The final screen does not match the frozen accepted digest index")
    if stage in {"all", "l1"}:
        score_l1(output, str(references), None)
    if stage in {"all", "l2"}:
        asyncio.run(compare(output, output / "pair-receipts", hosted=True, verification_model=verification_model))
    if l1_shards is not None:
        merge_l1(output, str(references), l1_shards, None)
    return stage in {"all", "publish"}


def bind_native_slots(rows: list[dict], slots: Iterable[tuple[str, str]], occupied: dict) -> list[dict]:
    """Keep existing digests and place new screened results only in open cohort slots."""
    available = {path: key for key, path in slots if path not in occupied}
    published = {row["final_digest"]: path for path, row in occupied.items() if row.get("final_digest")}
    bound = []
    for row in rows:
        original = row["original_status"]
        path = published.get(row["digest"])
        if path is None:
            path = original if original in available else next(iter(available), None)
        if path is None:
            continue
        key = available.pop(path, StoragePath(path).parent.name)
        published[row["digest"]] = path
        bound.append({
            **row, "key": key, "original_status": path, "prior_status": path,
            "validated_original_status": original,
        })
    return bound


def publish_screened_direct(pilot: StoragePath, output: StoragePath, runtime: str, family: str) -> None:
    """Record final L1 and apply the calibrated L2 disposition to exact native digests."""
    receipt = read(output / "receipt.json")
    if receipt["runtime"] != runtime or receipt["packet_sha256"] != FINAL_PACKET_SHA or receipt["family"] != family:
        raise ValueError("The direct canary receipt has different pins")
    if any(row.get("l2_verdict") != "INDEPENDENT" for row in receipt.get("retained_canary", ())):
        raise ValueError("Retained native canary tasks require independent final holdout receipts")
    rows = [
        {**item, "family": family, "final_digest": item["digest"]}
        for item in receipt["items"] if item["digest"]
    ]
    if not rows:
        print("P1_SCREENED_DIRECT_PUBLISH", family, 0, {}, flush=True)
        return
    screen = output / "final-digest-screen"
    authored_count = len(rows)
    if family == "longbench-v2":
        rows = longbench_screen_rows(screen, rows, measure=True)
        print("P1_LONGBENCH_DOCUMENT_CONTROL", len(rows), authored_count - len(rows), flush=True)
        if not rows:
            write(screen / "receipt.json", {
                **receipt, "items": [], "accepted": 0, "bands": {},
                "blocked_no_document_control": authored_count,
            })
            return
    index = screen / "accepted-index.json"
    references = pilot.parent.parent / "t6/writer-references-v1"
    l1_receipt = screen / "seed-decon-encoder-cpu.json"
    l2_receipt = screen / "l2-receipt.json"
    if l1_receipt.exists() and l2_receipt.exists():
        if read(index) != rows:
            raise ValueError("The native holdout receipts do not match the accepted digest index")
    else:
        run_screen("all", screen, index, references, rows, None, "mistralai/mistral-medium-3-5")
    calibration = read(l2_receipt)
    if any(
        calibration[key] != CONTROL_COUNT
        for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")
    ):
        raise ValueError("Direct final digest screening failed calibration")
    flags = set(read(l1_receipt)["flagged_seed_ids"])
    verdicts = read(screen / "l2-verdicts.json")
    independent = [
        {**row, "l1_flag": row["workpiece"] in flags, "l2_verdict": "INDEPENDENT"} for row in rows
        if verdicts[row["workpiece"]]["verdict"] == "INDEPENDENT"
    ]
    occupied = effective_slots(pilot / "chat")
    kept = bind_native_slots(independent, abandoned_slots(pilot.parent.parent, family), occupied)
    bands = Counter(row["difficulty"]["band"] for row in kept)
    screened = screen / "receipt.json"
    write(screened, {
        **receipt, "items": kept, "accepted": len(kept), "bands": bands,
        "l2_models": read(screen / "l2-models.json"),
        "holdout_declines": len(rows) - len(independent),
        "slots_filled_elsewhere": len(independent) - len(kept),
        "blocked_no_document_control": authored_count - len(rows),
    })
    publish_acceptances(pilot, screened, runtime)
    print("P1_SCREENED_DIRECT_PUBLISH", family, len(kept), dict(bands), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("run", type=StoragePath)
    parser.add_argument("family")
    parser.add_argument("runtime")
    parser.add_argument("writers", nargs="*")
    parser.add_argument("--stage", choices=("all", "prepare", "l1", "l2", "publish"), default="all")
    parser.add_argument("--snapshot", help="Screen a separate snapshot of completed work while the writer runs")
    parser.add_argument("--additional-run", type=StoragePath, action="append", default=[])
    parser.add_argument(
        "--exclude-snapshot", action="append", default=[],
        help="Skip digests in an existing frozen screen from the same writer",
    )
    parser.add_argument("--l1-shards", type=int)
    parser.add_argument("--project-from", help="Use the completed holdout partitions of an earlier snapshot")
    parser.add_argument("--project-shards", type=int, help="Number of L1 partitions in the earlier snapshot")
    parser.add_argument("--l2-verification-model")
    parser.add_argument("--replay-receipt", type=StoragePath, help="Limit publication to exact revalidated checkpoints")
    parser.add_argument("--workpiece-slot", action="append", default=[], help="Freeze only these slots from one writer")
    args = parser.parse_args()
    if args.l1_shards is not None and (args.stage != "publish" or args.l1_shards < 2):
        parser.error("--l1-shards requires publish and at least two completed L1 partitions")
    if args.l2_verification_model is not None and args.stage not in {"all", "l2"}:
        parser.error("--l2-verification-model requires a new L2 comparison")
    if args.snapshot is not None and not args.snapshot.replace("-", "").isalnum():
        parser.error("Snapshot names use letters, digits and hyphens")
    if args.project_from is not None or args.project_shards is not None:
        if (
            args.stage != "publish" or not args.snapshot or not args.project_from
            or args.project_from == args.snapshot or not args.project_from.replace("-", "").isalnum()
            or args.project_shards is None or args.project_shards < 2 or args.l1_shards is not None
        ):
            parser.error("Partial publication needs a separate parent snapshot with multiple L1 partitions")
    if args.replay_receipt and not args.snapshot:
        parser.error("Replayed checkpoints require a separately named screen")
    if args.workpiece_slot and (
        not args.snapshot or args.stage not in {"all", "prepare"} or args.additional_run
        or any(not slot.isascii() or not slot.isdecimal() for slot in args.workpiece_slot)
    ):
        parser.error("Workpiece selection requires a named screen of numeric slots from one writer")
    if args.additional_run and (
        not args.snapshot or len(set((args.run, *args.additional_run))) != 1 + len(args.additional_run)
    ):
        parser.error("A combined screen needs a named snapshot and distinct writer runs")
    if args.exclude_snapshot and (
        not args.snapshot or args.snapshot in args.exclude_snapshot
        or any(not name.replace("-", "").isalnum() for name in args.exclude_snapshot)
    ):
        parser.error("Existing screen exclusions require distinct snapshot names")
    root, run, family, runtime = args.root, args.run, args.family, args.runtime
    for writer in args.writers:
        wait_for_writer(writer)
    pilot = root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Cannot publish against a different pilot packet")
    output = run / (f"final-digest-screen-{args.snapshot}" if args.snapshot else "final-digest-screen")
    index = output / "accepted-index.json"
    references = root / "t6/writer-references-v1"
    if args.project_from and not index.exists():
        source = run / f"final-digest-screen-{args.project_from}"
        project_screened(source, output, references, args.project_shards, flat=True)
    published = frozenset()
    screening = frozenset()
    if args.snapshot and not index.exists():
        published = frozenset(
            row["final_digest"]
            for row in effective_slots(pilot / "chat").values()
            if row.get("family") == family and row.get("final_digest")
        )
        screening = frozenset(
            digest
            for name in args.exclude_snapshot
            for digest in screened_digests(run / f"final-digest-screen-{name}", family)
        )
    rows = accepted_snapshot(
        run, family, index if args.snapshot else None, published_digests=published, screening_digests=screening,
        additional_runs=tuple(args.additional_run), workpiece_slots=frozenset(args.workpiece_slot),
    )
    if args.replay_receipt:
        rows = replayed_authored_rows(rows, read(args.replay_receipt), runtime)
    if not rows:
        print("P1_1405_AUTHOR_PUBLISH_EMPTY", family, flush=True)
        return
    outcomes, bands, items = Counter(), Counter(), []
    if family == "longbench-v2":
        authored_count = len(rows)
        measure = args.stage in {"all", "prepare"} and not index.exists()
        rows = longbench_screen_rows(output, rows, measure=measure)
        blocked = authored_count - len(rows)
        if blocked:
            outcomes["blocked_no_document_control"] = blocked
        print("P1_LONGBENCH_DOCUMENT_CONTROL", len(rows), blocked, flush=True)
        if not rows:
            write(output / "receipt.json", {
                "family": family, "runtime": runtime, "packet_sha256": FINAL_PACKET_SHA,
                "items": [], "bands": bands, "outcomes": outcomes,
            })
            return
    if not run_screen(args.stage, output, index, references, rows, args.l1_shards, args.l2_verification_model):
        return
    paired = read(output / "l2-receipt.json")
    if any(
        paired[key] != CONTROL_COUNT for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")
    ):
        raise ValueError("Final digest paired review failed calibration")
    verdicts = read(output / "l2-verdicts.json")
    flags = set(read(output / "seed-decon-encoder-cpu.json")["flagged_seed_ids"])
    runs = pilot / "chat"
    prior = effective_slots(runs)
    identities = set()
    for original, status in slot_status_paths(runs, prior):
        if StoragePath(original).parent.parent.name != family or read(status)["terminal"] != Terminal.ACCEPTED:
            continue
        path = (
            StoragePath(prior[original]["replacement_workpiece"])
            if original in prior
            else status.parent / "workpiece.json"
        )
        piece = WORKPIECE.validate_json(path.read_bytes())
        identities.add(solver_identity(piece.submission.task))
    slots = iter((key, path) for key, path in abandoned_slots(root, family) if path not in prior)
    for row in rows:
        if verdicts[row["workpiece"]]["verdict"] != "INDEPENDENT":
            outcomes["holdout"] += 1
            continue
        piece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        submission = piece.submission
        if submission is None or submission.digest != row["final_digest"]:
            raise ValueError("A final workpiece changed during screening")
        identity = solver_identity(submission.task)
        if identity in identities:
            outcomes["duplicate_solver_input"] += 1
            continue
        replays = asyncio.run(judge_reference(submission.task))
        if replays:
            write(output / "oracle-replays" / f"{submission.digest}.json", replays)
            if sum(item["status"] == "graded" and item["reward"] == 1 for item in replays) < 4:
                outcomes["insufficient_reference_replay"] += 1
                continue
        slot = next(slots, None)
        if slot is None:
            break
        key, original = slot
        inputs = stage_authored_input(output, submission)
        difficulty = difficulty_receipt(piece.difficulty)
        if difficulty is None:
            raise ValueError("Accepted task lost its measured difficulty")
        bands[difficulty["band"]] += 1
        items.append(
            {
                **row,
                "key": key,
                "original_status": original,
                "prior_status": original,
                "digest": submission.digest,
                "input": str(inputs),
                "difficulty": difficulty,
                "l1_flag": row["workpiece"] in flags,
                "l2_verdict": "INDEPENDENT",
            }
        )
        identities.add(identity)
    receipt = output / "receipt.json"
    write(
        receipt,
        {
            "family": family,
            "runtime": runtime,
            "packet_sha256": FINAL_PACKET_SHA,
            "l2_models": read(output / "l2-models.json"),
            "items": items,
            "bands": bands,
            "outcomes": outcomes,
        },
    )
    total = publish_acceptances(pilot, receipt, runtime)
    print(
        "P1_1405_AUTHOR_PUBLISH",
        family,
        json.dumps(
            {
                "published_family_index": total,
                "introduced": len(items),
                "declines": outcomes,
                "bands": bands,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
