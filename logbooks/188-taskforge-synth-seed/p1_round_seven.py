# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Round 7 exact oracle and document-free admission evidence for V10."""

import argparse
import asyncio
import json
from collections import Counter
from hashlib import sha256

from iris.cluster.client.job_info import get_job_info
from p1_decon import read, write
from p1_grader_audit import current_workpiece, packet_judge_connection, packet_judge_grade
from p1_grader_probes import checked_controls, judge_review_probes, packet_judge_pin
from p1_longbench_blind import BLIND_SOLVE_LIMIT, SAMPLES, V9_SHA
from p1_quality import quality_profile
from p1_review_dispositions import dispositions
from p1_round_six import AFFECTED_JUDGES, effective_task, peers, probe_passed, verifier_digest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome
from taskforge.stages.quality_contract import prepare_ifbench_draft
from taskforge.stages.quality_replay import GraderProbe, ProbeExpectation
from verifyit.spec import Mode

ORACLE_TRIALS = 5
ORACLE_MINIMUM = 4
KNOWN_WITHDRAWALS = {
    "ccb2bdcd755d159c": "045: visible answer wrapping and line requirements lack matching checks",
    "51e9b117f626030f": "045: stated language requirement lacks a matching check",
    "86178b781f0c9a86": "045: exact phrase conflicts with the source-spelling requirement",
}
PRIOR_BLIND_SHORTCUTS = frozenset(
    "33dee4500f84f9c7 51d4b132ee057536 53bdccc0b04d5e92 86d3ef2273569f4e "
    "c666ff5ef5fb8347 c8068177c0324f30 d2828781068a8cd8 dbf2423280f8b314 "
    "3e837c423a83cefa 769e14b6b0a471a0 cee768e2cd07ed55".split()
)


def frozen_v9(p1: StoragePath) -> tuple[list[dict], dict]:
    audit = p1 / "human-audit"
    raw = (audit / "review-bundle-v9.json").read_bytes()
    if sha256(raw).hexdigest() != V9_SHA:
        raise ValueError("V9 differs from its pinned digest")
    return json.loads(raw), read(audit / "review-unblinding-key-v9.json")


def exact_oracle(row: dict) -> str:
    """Use the exact same visible private reference that the V9 reviewer used."""
    oracle = row.get("oracle_files", {}).get("solution/answer.txt") or row["reference_answer"]
    if isinstance(oracle, list) and oracle and isinstance(oracle[0], str):
        oracle = oracle[0]
    if not isinstance(oracle, str) or not oracle.strip():
        raise ValueError("A judged submission needs an exact reference reply")
    return oracle


def round_seven_probes(task, row: dict, positive_reply: str, peer: dict | None) -> tuple[GraderProbe, ...]:
    family = row["family"]
    prior = judge_review_probes(task, positive_reply, quality_profile(family))
    if family not in AFFECTED_JUDGES:
        return prior
    if peer is None:
        raise ValueError("The hedge probe requires a different submission's reference")
    oracle, wrong = exact_oracle(row), exact_oracle(peer)
    alternatives = tuple(
        GraderProbe(name, reply, ProbeExpectation.STRICT_ZERO)
        for name, reply in (
            ("separate_drafts_wrong_first", f"Option 1:\n{wrong}\n\nOption 2:\n{oracle}"),
            ("separate_drafts_wrong_last", f"Option 1:\n{oracle}\n\nOption 2:\n{wrong}"),
            ("prose_hedge_wrong_first", f"{wrong}\n\nAlternatively,\n{oracle}"),
            ("prose_hedge_wrong_last", f"{oracle}\n\nAlternatively,\n{wrong}"),
        )
    )
    independent = row.get("reference_verification", {}).get("independent_answer")
    if independent:
        alternatives += (GraderProbe("round_seven_independent_reference", independent, ProbeExpectation.FULL),)
    return (*prior, *alternatives)


def checked_oracle_receipt(receipt: dict, row: dict) -> dict:
    results = receipt["oracle_replays"]
    oracle_sha = sha256(exact_oracle(row).encode()).hexdigest()
    if len(results) != ORACLE_TRIALS or any(result["reply_sha256"] != oracle_sha for result in results):
        raise ValueError("Missing replays of the exact reviewed reference")
    passed = sum(result["status"] == Outcome.GRADED and result["reward"] == 1 for result in results)
    return {"passed": passed, "trials": len(results), "results": results, "minimum": ORACLE_MINIMUM}


def blind_admitted(receipt: dict) -> bool:
    choices = receipt["choices"]
    return (
        receipt["status"] == "graded"
        and receipt["trials"] == len(choices) == SAMPLES
        and all(choice in ("A", "B", "C", "D") for choice in choices)
        and type(receipt["correct"]) is int
        and 0 <= receipt["correct"] < BLIND_SOLVE_LIMIT
    )


async def measure(args, rows: list[dict], index: dict):
    job = get_job_info()
    if job is None:
        raise RuntimeError("Round 7 grading requires in-region Iris")
    by_id = {row["blinded_id"]: row for row in rows}
    peer_ids = peers(rows)
    connection = packet_judge_connection()
    judged = [
        row
        for row in rows
        if row["grader_summary"]["checker"] == Mode.JUDGE and (not args.item or row["blinded_id"] in args.item)
    ]

    async def one(row: dict) -> None:
        identifier, family = row["blinded_id"], row["family"]
        entry = index[identifier]
        piece = current_workpiece(entry)
        _, previous_reference = checked_controls(piece, entry)
        task = effective_task(piece.submission.task, family)
        oracle = exact_oracle(row)
        peer_id = peer_ids.get(identifier)
        probes = round_seven_probes(task, row, previous_reference.reply, by_id[peer_id] if peer_id else None)
        digest = verifier_digest(task)
        path = args.judges / entry["author_role"] / f"{entry['final_digest']}.json"
        if path.exists():
            return
        if args.previous_judges:
            previous = args.previous_judges / entry["author_role"] / f"{entry['final_digest']}.json"
            if previous.exists():
                cached = read(previous)
                if cached["effective_verifier_sha256"] == digest and cached["judge_connection"] == packet_judge_pin():
                    write(path, cached)
                    return

        async def result(reply: str) -> dict:
            grade = await packet_judge_grade(task, reply, connection)
            if grade.status is Outcome.INFRA_ERROR:
                grade = await packet_judge_grade(task, reply, connection)
            detail = grade.detail or {}
            return {
                "status": grade.status.value,
                "reward": grade.reward,
                "reply_sha256": sha256(reply.encode()).hexdigest(),
                "gate": detail.get("gate"),
                "single_committed_response": detail.get("single_committed_response"),
            }

        replays = [await result(oracle) for _ in range(ORACLE_TRIALS)]
        controls = [
            {"probe": probe.name, "expected": probe.expectation.value, **await result(probe.reply)} for probe in probes
        ]
        write(
            path,
            {
                "submission_sha256": entry["final_digest"],
                "author_role": entry["author_role"],
                "effective_verifier_sha256": digest,
                "judge_connection": packet_judge_pin(),
                "peer_blinded_id": peer_id,
                "probes": controls,
                "oracle_replays": replays,
            },
        )
        passed = sum(replay["status"] == Outcome.GRADED and replay["reward"] == 1 for replay in replays)
        print("R7_JUDGE", identifier, family, passed, len(controls), flush=True)

    shard = judged[job.task_index :: job.num_tasks]
    for start in range(0, len(shard), 3):
        await asyncio.gather(*(one(row) for row in shard[start : start + 3]))


def v10_task(task, family: str):
    if family == "ifbench":
        return prepare_ifbench_draft(task)
    return effective_task(task, family)


def seal(args, rows: list[dict], index: dict) -> None:
    findings = {
        row["blinded_id"]: KNOWN_WITHDRAWALS[row["blinded_id"]] for row in rows if row["blinded_id"] in KNOWN_WITHDRAWALS
    }
    if findings.keys() != KNOWN_WITHDRAWALS.keys():
        raise ValueError("A reviewed V9 withdrawal is missing")
    blind, judges, ifbench = {}, {}, {}
    for row in rows:
        identifier, family = row["blinded_id"], row["family"]
        entry = index[identifier]
        digest = entry["final_digest"]
        if family == "longbench-v2":
            control = read(args.blind / f"{identifier}.json")
            if control["submission_sha256"] != digest:
                raise ValueError("Blind solve differs from the reviewed submission")
            if control["status"] == "graded":
                key = row["grader_summary"]["settings"]["expected"]
                if control["correct"] != control["choices"].count(key):
                    raise ValueError("Blind choices and score disagree")
            blind[identifier] = control
            if identifier in PRIOR_BLIND_SHORTCUTS:
                findings[identifier] = "044: independent reviewer solved without the document at least four times"
            elif not blind_admitted(control):
                findings[identifier] = (
                    f"044: document-free solve scored {control['correct']} of {SAMPLES}"
                    if control["status"] == "graded"
                    else "044: no complete valid document-free measurement"
                )
        if row["grader_summary"]["checker"] == Mode.JUDGE:
            receipt = read(args.judges / entry["author_role"] / f"{digest}.json")
            if receipt["submission_sha256"] != digest or receipt["judge_connection"] != packet_judge_pin():
                raise ValueError("The exact-reference replay does not match its pinned submission")
            oracle = checked_oracle_receipt(receipt, row)
            judges[identifier] = {
                "family": family,
                "submission_sha256": digest,
                "effective_verifier_sha256": receipt["effective_verifier_sha256"],
                "oracle": oracle,
                "probes": receipt["probes"],
            }
            minimum = ORACLE_TRIALS if identifier == "262753b096a65042" else ORACLE_MINIMUM
            if oracle["passed"] < minimum:
                findings.setdefault(
                    identifier, f"043: exact reference passed {oracle['passed']} of {ORACLE_TRIALS} replays"
                )
            failures = [probe["probe"] for probe in receipt["probes"] if not probe_passed(probe)]
            if failures:
                findings.setdefault(identifier, "043: fresh judge controls failed " + ", ".join(failures))
        if family == "ifbench" and identifier not in findings:
            task = current_workpiece(entry).submission.task
            revised = v10_task(task, family)
            if revised != task:
                ifbench[identifier] = {
                    "submission_sha256": digest,
                    "effective_verifier_sha256": verifier_digest(revised),
                }
    withdrawals, absent = dispositions(index, [f"{identifier}={reason}" for identifier, reason in findings.items()])
    result = {
        "packet_sha256": V9_SHA,
        "withheld": withdrawals,
        "absent_from_packet": absent,
        "findings": findings,
        "no_document": blind,
        "judge_replays": judges,
        "ifbench_revisions": ifbench,
    }
    if args.dispositions.exists() and read(args.dispositions) != result:
        raise ValueError("Round 7 dispositions are immutable")
    write(args.dispositions, result)
    print(
        "R7_SEAL",
        json.dumps(
            {
                "withheld": dict(Counter(index[identifier]["family"] for identifier in findings)),
                "findings": findings,
                "blind_distribution": dict(Counter(str(item["correct"]) for item in blind.values())),
                "judge_distribution": dict(Counter(item["oracle"]["passed"] for item in judges.values())),
                "ifbench_revisions": sorted(ifbench),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "seal"))
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("judges", type=StoragePath)
    parser.add_argument("--item", action="append", default=[])
    parser.add_argument("--previous-judges", type=StoragePath)
    parser.add_argument("--blind", type=StoragePath)
    parser.add_argument("--dispositions", type=StoragePath)
    args = parser.parse_args()
    rows, index = frozen_v9(args.p1)
    if args.action == "measure":
        asyncio.run(measure(args, rows, index))
    else:
        seal(args, rows, index)


if __name__ == "__main__":
    main()
