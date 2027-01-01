# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Corroborate zero-agreement direct SimpleQA references outside the counterpart trials."""

import argparse
import asyncio
from hashlib import sha256

from p1_decon import read, write
from p1_grader_audit import blind_solve, packet_judge_connection, packet_judge_grade
from p1_grader_probes import packet_judge_pin
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome
from taskforge.llm.client import ModelUnavailable
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.policy import load_policy
from taskforge.policy.defaults import DEFAULTS_DIR


async def corroborate(pilot: StoragePath, receipt_file: StoragePath, runtime: str) -> None:
    """Persist a separately solved and graded fact for each disputed reference."""
    receipt = read(receipt_file)
    if receipt["packet_sha256"] != FINAL_PACKET_SHA or receipt["runtime"] != runtime:
        raise ValueError("Independent fact check requires the pilot packet and runtime pins")
    if receipt["family"] != "simpleqa-verified":
        raise ValueError("This corroboration applies only to direct factual items")
    policy = load_policy(DEFAULTS_DIR)
    connection = packet_judge_connection()
    directory = pilot / "direct-materialization/simpleqa-verified/reference-evidence"
    for row in (*receipt.get("retained_canary", ()), *receipt["items"]):
        digest = row.get("digest")
        if not digest or row["difficulty"]["counterpart_pass_rate"] != 0:
            continue
        path = directory / f"{digest}.json"
        if path.exists() and read(path)["verdict"] == "SUPPORTED":
            continue
        workpiece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        submission = workpiece.submission
        if workpiece.terminal is not Terminal.ACCEPTED or submission is None or submission.digest != digest:
            raise ValueError("Factual reference review received a different checkpoint")
        trials = []
        for role in ("deepseek", "mistral"):
            try:
                model, (answer,) = await blind_solve(role, policy, submission.task, 1, hosted=True)
            except ModelUnavailable:
                trials.append({"role": role, "status": "unavailable"})
                continue
            reward = await packet_judge_grade(submission.task, answer, connection)
            trials.append(
                {"provider": "OpenRouter", "model": model, "answer_sha256": sha256(answer.encode()).hexdigest(),
                 "status": reward.status.value, "reward": reward.reward}
            )
            if reward.status is Outcome.GRADED and reward.reward == 1:
                break
        supported = any(trial["status"] == Outcome.GRADED and trial.get("reward") == 1 for trial in trials)
        verdict = "SUPPORTED" if supported else "UNRESOLVED"
        write(path, {"submission_sha256": digest, "judge": packet_judge_pin(), "trials": trials, "verdict": verdict})
        print("P1_DIRECT_FACT_REFERENCE", verdict, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=StoragePath)
    parser.add_argument("receipt", type=StoragePath)
    parser.add_argument("--runtime", required=True)
    args = parser.parse_args()
    asyncio.run(corroborate(args.pilot, args.receipt, args.runtime))


if __name__ == "__main__":
    main()
