# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the unchanged 09-21 base using the reconstructed October SWE protocol."""

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx
from eos_probe import END_OF_TURN, check_eos_metadata, stage_export
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.runner import HarborExecutor
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import RemoteInferenceSession, _prepared_local_inference
from phase2_evaluate import LANE
from phase2_evaluate import launch_spec as phase2_spec
from phase2_inputs import ROOT as PHASE2_ROOT
from rigging.filesystem.s3_compat import configure_coreweave_s3, fsspec_s3_conf
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from seal_evaluation import read_trial, scored_reward

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import prepare_evaluation_batch

ATTEMPTS = 8
TASK_COUNT = 100
S3_ENDPOINT = "https://cwobject.com"
ROOT = PHASE2_ROOT.removesuffix("/phase2-v1") + "/phase2b-v1"
RUN_ID = "sftscale134-phase2b-base-v3"
POLICY = LANE / "phase2b_mini_swe.yaml"


def score_results(executor: HarborExecutor, output_dir: str) -> dict:
    """Use all assigned attempts, including infrastructure failures as zeros."""
    tasks = json.loads((LANE / "task-pins.json").read_text())["swe100"]["tasks"]
    pins = {row["task_id"]: row["content_hash"].removeprefix("sha256:") for row in tasks}
    (lock,) = (StoragePath(output_dir) / "harbor_jobs/*/lock.json").glob()
    lock_bytes = lock.read_bytes()
    locked = Counter(
        (row["task"]["name"], row["task"]["digest"].removeprefix("sha256:")) for row in json.loads(lock_bytes)["trials"]
    )
    if len(pins) != TASK_COUNT or locked != {(task, digest): ATTEMPTS for task, digest in pins.items()}:
        raise ValueError(f"Unexpected Phase 2b cohort in {lock}")

    attempts: Counter[str] = Counter()
    successes: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    wins_by_error: Counter[str] = Counter()
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for path, raw, digest in pool.map(read_trial, sorted((lock.parent / "*/result.json").glob(), key=str)):
            if not raw.get("finished_at"):
                continue
            task = Path(raw["config"]["task"]["path"]).name
            if task not in pins or raw["trial_name"] != path.parent.name:
                raise ValueError(f"Unexpected Phase 2b trial identity in {path}")
            attempts[task] += 1
            score, error = scored_reward(raw, executor.config.error_taxonomy)
            if score not in (None, 0, 1):
                raise ValueError(f"Expected one binary SWE reward in {path}")
            if error:
                errors[error] += 1
            if score == 1:
                successes[task] += 1
                if error:
                    wins_by_error[error] += 1
            rows.append({"task": task, "score": score, "error": error, "result": str(path), "sha256": digest})
    if any(count > ATTEMPTS for count in attempts.values()) or sum(attempts.values()) != TASK_COUNT * ATTEMPTS:
        raise ValueError(f"Expected {TASK_COUNT * ATTEMPTS} finished attempts, got {sum(attempts.values())}")

    return {
        "run_id": RUN_ID,
        "lock": str(lock),
        "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "assigned": TASK_COUNT * ATTEMPTS,
        "reward_available": sum(row["score"] is not None for row in rows),
        "pass@1": sum(successes.values()) / (TASK_COUNT * ATTEMPTS),
        "pass@8": len(successes) / TASK_COUNT,
        "errors": dict(errors),
        "verified_wins_by_error": dict(wins_by_error),
        "trials": rows,
    }


def main() -> None:
    # The Internet-only task reaches the same regional bucket through public S3 ingress.
    os.environ["CW_S3_ENDPOINT"] = S3_ENDPOINT
    os.environ["AWS_ENDPOINT_URL"] = S3_ENDPOINT
    os.environ["FSSPEC_S3"] = json.dumps(fsspec_s3_conf(S3_ENDPOINT))
    configure_coreweave_s3()
    priority = priority_band_value("batch")
    root = StoragePath(ROOT)
    receipts = root / RUN_ID
    base_spec = phase2_spec(StoragePath(PHASE2_ROOT), "base")
    model = stage_export(base_spec.model)
    eos_ids = check_eos_metadata(model)
    (receipts / "startup.json").write_text(json.dumps({"run_id": RUN_ID, "model": model.identity}) + "\n")
    spec = replace(
        base_spec,
        model=model,
        evals=(HarborDefinition("swe100-mini-swe-october", POLICY),),
        records_prefix=str(root),
        run_id=RUN_ID,
        priority_band=priority,
    )
    batch = prepare_evaluation_batch(spec)
    (evaluation,) = batch.evaluations
    executor = cast(HarborExecutor, evaluation.executor)
    env_keys = (*executor.secret_env_keys, "HF_TOKEN")
    driver_env = {key: value for key in env_keys if (value := get_secret(key))}
    if not all(key in driver_env for key in executor.secret_env_keys):
        raise ValueError("Phase 2b requires its Daytona evaluation credential")

    config = inference_config_for_model(
        model, batch.accelerator, env_vars={}, api_model=batch.api_model, priority=priority, instances=1
    )
    os.environ.update(config.iris.worker_environment.env_vars)

    # The driver and candidate communicate over loopback inside the same Iris task.
    with _prepared_local_inference(config.model, config.engine, config.iris) as local:
        endpoint = local.model.endpoint
        response = httpx.post(
            f"{endpoint.base_url}/chat/completions",
            json={
                "model": endpoint.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "logit_bias": {str(END_OF_TURN): 100},
                "temperature": 0,
                "max_tokens": 2,
            },
            timeout=120,
        )
        response.raise_for_status()
        (choice,) = response.json()["choices"]
        if (choice["finish_reason"], choice.get("stop_reason")) != ("stop", END_OF_TURN):
            raise ValueError("The unchanged September base did not stop at its expected EOS token")
        (receipts / "eos.json").write_text(json.dumps({"eos_ids": eos_ids, "stop_reason": END_OF_TURN}) + "\n")
        session = RemoteInferenceSession(
            model=local.model,
            jobs=(),
            endpoint_name=endpoint.base_url,
            endpoint_health_timeout_seconds=120,
            streaming=False,
            tensor_parallel_size=local.tensor_parallel_size or 1,
            backend_name=local.backend_name,
        )
        executor(session, evaluation.identity.output_dir, driver_env, backend_state=session.backend_state)

    summary = score_results(executor, evaluation.identity.output_dir)
    (receipts / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "trials"}), flush=True)


if __name__ == "__main__":
    main()
