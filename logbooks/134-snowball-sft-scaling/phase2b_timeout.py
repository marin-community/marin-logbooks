# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select and score only the timed-out assignments from the sealed Phase 2b base."""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from marin.evaluation.harbor.agent_context import CANDIDATE_API_KEY_ENV
from marin.evaluation.harbor.driver_config import HarborRuntimeOverlay, _stream_driver, harbor_runtime_command
from marin.evaluation.harbor.runner import HarborExecutor
from marin.inference.iris import RemoteInferenceSession
from rigging.filesystem.storage_path import StoragePath
from seal_evaluation import read_trial, scored_reward

TIMEOUT_RUN = "sftscale134-phase2b-base-timeout8x-v1"
TIMEOUT_ERROR = "AgentTimeoutError"
TIMEOUT_MULTIPLIER = 8.0
ASSIGNMENTS = 102


def timeout_plan(base_bytes: bytes, base_sha256: str) -> tuple[dict, list[dict]]:
    if hashlib.sha256(base_bytes).hexdigest() != base_sha256:
        raise ValueError("Unexpected Phase 2b base seal digest")
    base = json.loads(base_bytes)
    rows = [row for row in base["trials"] if row["error"] == TIMEOUT_ERROR]
    if base["assigned"] != 800 or len(rows) != ASSIGNMENTS or len({row["result"] for row in rows}) != ASSIGNMENTS:
        raise ValueError("The sealed base must contain 102 distinct agent timeouts across 800 assignments")
    lock_bytes = StoragePath(base["lock"]).read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != base["lock_sha256"]:
        raise ValueError("Unexpected Phase 2b base lock digest")
    lock = json.loads(lock_bytes)
    digests = {trial["task"]["name"]: trial["task"]["digest"] for trial in lock["trials"]}
    assignments = [{**row, "task_digest": digests[row["task"]]} for row in rows]
    return base, assignments


def run_diagnostic(
    executor: HarborExecutor,
    session: RemoteInferenceSession,
    driver_env: dict[str, str],
    output: StoragePath,
    assignments: list[dict],
) -> None:
    endpoint = session.model.endpoint
    overlay = HarborRuntimeOverlay(
        job_name=TIMEOUT_RUN,
        jobs_dir=str(output / "harbor_jobs"),
        dataset_path=None,
        endpoint_url=endpoint.base_url,
        served_model=endpoint.model,
        model_identity=executor.model_config.location,
        task_limit=None,
        model_agent_kwargs=dict(executor.model_agent_kwargs),
        verifier_env={},
        archive_root=str(output),
        archive_dataset=executor.config.record_dataset,
    )
    env = {**driver_env, CANDIDATE_API_KEY_ENV: endpoint.api_key or "EMPTY"}
    with TemporaryDirectory(prefix="phase2b-timeout8x-") as directory:
        request = Path(directory) / "request.json"
        request.write_text(
            json.dumps(
                {
                    "policy": json.loads(executor.config.stable_policy_json),
                    "overlay": asdict(overlay),
                    "assignments": assignments,
                    "timeout_multiplier": TIMEOUT_MULTIPLIER,
                }
            )
        )
        request.chmod(0o600)
        script = Path(__file__).with_name("phase2b_timeout_driver.py")
        _stream_driver(harbor_runtime_command(script, str(request)), env, session.backend_state)


def score_diagnostic(executor: HarborExecutor, output: StoragePath, base: dict, assignments: list[dict]) -> dict:
    job = output / "harbor_jobs" / TIMEOUT_RUN
    aggregate = json.loads((job / "result.json").read_bytes())
    if not aggregate.get("finished_at") or aggregate.get("n_total_trials") != ASSIGNMENTS:
        raise ValueError("The 102-attempt diagnostic has not finished")
    counts = Counter(row["task"] for row in assignments)
    outcomes = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for path, result, digest in pool.map(read_trial, sorted((job / "*/result.json").glob(), key=str)):
            if not result.get("finished_at") or result["trial_name"] != path.parent.name:
                continue
            config = result["config"]
            if config["timeout_multiplier"] != TIMEOUT_MULTIPLIER:
                raise ValueError(f"Unexpected timeout multiplier for {path}")
            score, error = scored_reward(result, executor.config.error_taxonomy)
            if score not in (None, 0, 1):
                raise ValueError(f"Expected a binary SWE reward for {path}")
            task = Path(config["task"]["path"]).name
            outcomes.append({"task": task, "score": score, "error": error, "result": str(path), "sha256": digest})
    if Counter(row["task"] for row in outcomes) != counts:
        raise ValueError("Diagnostic results do not exactly cover the 102 selected assignments")
    base_wins = [row for row in base["trials"] if row["score"] == 1]
    retained_wins = [row for row in base_wins if row["error"] != TIMEOUT_ERROR]
    diagnostic_wins = [row for row in outcomes if row["score"] == 1]
    merged_wins = retained_wins + diagnostic_wins
    return {
        "run_id": TIMEOUT_RUN,
        "assigned": ASSIGNMENTS,
        "distinct_tasks": len(counts),
        "timeout_multiplier": TIMEOUT_MULTIPLIER,
        "previous_timeout_passes": len(base_wins) - len(retained_wins),
        "diagnostic_passes": len(diagnostic_wins),
        "diagnostic_ungraded": sum(row["score"] is None for row in outcomes),
        "diagnostic_errors": dict(Counter(row["error"] for row in outcomes if row["error"])),
        "base_pass@1": base["pass@1"],
        "base_pass@8": base["pass@8"],
        "counterfactual_pass@1": len(merged_wins) / base["assigned"],
        "counterfactual_pass@8": len({row["task"] for row in merged_wins})
        / len({row["task"] for row in base["trials"]}),
        "assignments": assignments,
        "trials": outcomes,
    }
