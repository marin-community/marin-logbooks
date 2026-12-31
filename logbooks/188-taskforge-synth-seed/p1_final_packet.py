# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal the clean P1 packet with the narrow Round 8 corrections."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from p1_closed_form import packet_answer_reward
from p1_decon import read, write
from p1_grader_audit import current_workpiece
from p1_review_bundle import encoded
from p1_review_refresh import bound_controls, difficulty_yield, reproducible_verifier, verify_presentation
from p1_round_seven import exact_oracle, v10_task
from p1_round_six import verifier_digest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import VerifyitGrader, verifyit_spec
from verifyit.modes.ifeval import CONSTRAINTS
from verifyit.spec import IfevalSpec

V10_SHA = "be1583dc7e3edcffec1d00d1d936951423995e800b1e698906eef7ece9870586"
BASE_RUNTIME = "104e643393ba010fbdecdae88a30d58f0ffcc16f"
FINAL_RUNTIME = "7e16039142dad18095b5ed131f77eadce6bb7a79"
AMBIGUOUS_ARC = "bce93b199cba2d01"
DOUBLE_HIGHLIGHTS = "22325d718a4b31ea"
IFBENCH_APOSTROPHES = frozenset(
    (DOUBLE_HIGHLIGHTS, "2d2ca60e0429fe06", "5704ad5e223b26a8", "78f3fd9e4cf986d8", "d82ca629b319cf8b")
)


def replay_ifbench(row: dict, entry: dict, root: Path) -> dict:
    """Grade the exact oracle and the issue probes on the packet's runtime spec."""
    identifier = row["blinded_id"]
    piece = current_workpiece(entry)
    assert piece.submission is not None
    task = v10_task(piece.submission.task, "ifbench")
    assert isinstance(task.grader, VerifyitGrader)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, IfevalSpec)
    reply = exact_oracle(row)
    reward = packet_answer_reward(task, spec, reply, root)
    if reward != 1:
        raise ValueError(f"ISSUE-046 rejected the IFBench oracle for {identifier}")
    probes = {}
    if identifier in IFBENCH_APOSTROPHES:
        params = next(check.params for check in spec.constraints if check.name == "count:count_unique")
        check = CONSTRAINTS["count:count_unique"]
        probes["straight_and_curly_duplicate"] = check("it's fine and it\u2019s done", params)[0]
        probes["distinct_possessive"] = check("tomorrow tomorrow\u2019s", params)[0]
        if probes != {"straight_and_curly_duplicate": False, "distinct_possessive": True}:
            raise ValueError(f"Incorrect apostrophe handling for {identifier}")
    if identifier == DOUBLE_HIGHLIGHTS:
        name = "detectable_format:number_highlighted_sections"
        params = next(check.params for check in spec.constraints if check.name == name)
        highlight_checks = {
            "double_asterisks": CONSTRAINTS[name]("**one** **two** **three** **four**", params)[0],
            "single_asterisks": CONSTRAINTS[name]("*one* *two* *three* *four*", params)[0],
            "triple_asterisks": CONSTRAINTS[name]("***one*** ***two*** ***three*** ***four***", params)[0],
        }
        if highlight_checks != {"double_asterisks": True, "single_asterisks": False, "triple_asterisks": False}:
            raise ValueError("The reported IFBench item must require double-asterisk highlights")
        probes.update(highlight_checks)
    result = {
        "submission_sha256": entry["final_digest"],
        "effective_verifier_sha256": verifier_digest(task),
        "oracle_sha256": sha256(reply.encode()).hexdigest(),
        "oracle_reward": reward,
        "runtime": FINAL_RUNTIME,
        "constraint_probes": probes,
    }
    if identifier in IFBENCH_APOSTROPHES:
        reproducible_verifier(row["grader_summary"], task.grader)
        row["ifbench_round_eight_replay"] = result
        receipt = row["control_receipt"]
        row["control_receipt"] = bound_controls(
            entry["final_digest"], receipt["controls"], effective_verifier=result["effective_verifier_sha256"]
        )
    return result


def final_packet(audit: StoragePath) -> tuple[bytes, dict, dict, dict]:
    raw = (audit / "review-bundle-v10.json").read_bytes()
    if sha256(raw).hexdigest() != V10_SHA:
        raise ValueError("The clean V10 input differs from its reviewed digest")
    original = json.loads(raw)
    key = read(audit / "review-unblinding-key-v10.json")
    receipt = read(audit / "review-bundle-v10-receipt.json")
    counts = Counter(row["family"] for row in original)
    if (
        len(original) != 398
        or counts != receipt["families"]
        or receipt["sha256"] != V10_SHA
        or set(key) != {row["blinded_id"] for row in original}
    ):
        raise ValueError("The V10 key or receipt does not cover the reviewed roster")
    withdrawal = next(row for row in original if row["blinded_id"] == AMBIGUOUS_ARC)
    if withdrawal["family"] != "arc-agi-2":
        raise ValueError("ISSUE-046 withdrawal must be from ARC")
    withdrawn = key.pop(AMBIGUOUS_ARC)
    rows = [row for row in original if row["blinded_id"] != AMBIGUOUS_ARC]
    ifbench = {row["blinded_id"]: row for row in rows if row["family"] == "ifbench"}
    if not IFBENCH_APOSTROPHES <= ifbench.keys():
        raise ValueError("The V10 packet lacks a reported IFBench item")
    with TemporaryDirectory(prefix="taskforge-ifbench-issue-046-") as directory:
        replays = {
            identifier: replay_ifbench(row, key[identifier], Path(directory)) for identifier, row in ifbench.items()
        }
    verify_presentation(rows, require_judge_probes=True, require_judge_pin=True)
    counts["arc-agi-2"] -= 1
    receipt["cohorts"][withdrawn["cohort"]] -= 1
    exclusions = receipt["review_exclusions_by_family"]
    exclusions["arc-agi-2"] = exclusions.get("arc-agi-2", 0) + 1
    bands = difficulty_yield(rows, {entry["workpiece"] for entry in key.values()}, key, include_revision_outcomes=True)
    payload = encoded(rows)
    receipt.update(
        items=len(rows),
        families=counts,
        bytes=len(payload),
        sha256=sha256(payload).hexdigest(),
        truncated=sum(row["evidence_truncated"] for row in rows),
        l1_flags=sum(row["holdout_receipt"]["l1_flag"] for row in rows),
        l2=Counter(row["holdout_receipt"]["l2_verdict"] for row in rows),
        difficulty_hardening_by_family=bands,
        difficulty_by_family={family: values["shipped"] for family, values in bands.items()},
        base_runtime=BASE_RUNTIME,
        runtime=FINAL_RUNTIME,
        reviewed_v10_sha256=V10_SHA,
    )
    evidence = {
        "packet_sha256": receipt["sha256"],
        "withdrawn": {
            AMBIGUOUS_ARC: {
                "family": "arc-agi-2",
                "submission_sha256": withdrawn["final_digest"],
                "reason": "Both stacking rules fit all five train pairs and give different test grids.",
            }
        },
        "ifbench": replays,
    }
    return payload, key, receipt, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("p1", type=StoragePath)
    args = parser.parse_args()
    audit = args.p1 / "human-audit"
    payload, key, receipt, evidence = final_packet(audit)
    bundle = audit / "review-bundle-v11.json"
    documents = (
        (audit / "review-unblinding-key-v11.json", key),
        (audit / "review-bundle-v11-receipt.json", receipt),
        (args.p1 / "r9/response-r8-item-evidence.json", evidence),
    )
    if args.action == "build":
        if bundle.exists() and bundle.read_bytes() != payload:
            raise ValueError("The final packet already has different bytes")
        for path, document in documents:
            if path.exists() and read(path) != document:
                raise ValueError("A final packet receipt already contains different data")
        for path, document in documents:
            write(path, document)
        bundle.write_bytes(payload)
    if bundle.read_bytes() != payload or any(read(path) != document for path, document in documents):
        raise ValueError("The final packet did not reproduce on readback")
    summary_fields = (
        "items",
        "families",
        "bytes",
        "sha256",
        "l1_flags",
        "l2",
        "truncated",
        "runtime",
        "difficulty_by_family",
    )
    summary = {field: receipt[field] for field in summary_fields}
    summary["ifbench_oracles_passed"] = len(evidence["ifbench"])
    summary["withdrawn"] = list(evidence["withdrawn"])
    print("P1_FINAL_PACKET", args.action, json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
