# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate September Snowball and its SFT arm with the reconstructed October SWE protocol."""

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx
import numpy as np
from eos_probe import END_OF_TURN, check_eos_metadata, stage_export
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.runner import HarborExecutor
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import RemoteInferenceSession, _prepared_local_inference
from phase2_evaluate import LANE
from phase2_evaluate import launch_spec as phase2_spec
from phase2_inputs import ROOT as PHASE2_ROOT
from phase2b_timeout import TIMEOUT_RUN, run_diagnostic, score_diagnostic, timeout_plan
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
BASE_SEAL_SHA256 = "a8905b7096acbb36219c51e318a756453d668cb93d97af9ab1de6c6b8301c5b0"
OCTOBER_BASE = (0.193, 0.46)
OCTOBER_SFT = (0.499, 0.73)
COMMAND_OUTPUT_LOST = "CommandOutputLost"
POLICY = LANE / "phase2b_mini_swe.yaml"


def with_submission_failures(executor: HarborExecutor) -> HarborExecutor:
    """Classify command capture broken after startup as a submission failure."""
    config = executor.config
    taxonomy = replace(config.error_taxonomy, agent=config.error_taxonomy.agent | {COMMAND_OUTPUT_LOST})
    return replace(executor, config=replace(config, error_taxonomy=taxonomy))


def score_results(executor: HarborExecutor, output_dir: str, run_id: str = RUN_ID) -> dict:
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
            if error == COMMAND_OUTPUT_LOST and error in executor.config.error_taxonomy.agent:
                score = 0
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
        "run_id": run_id,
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


def compare_arms(base_bytes: bytes, sft: dict) -> dict:
    """Resample task pairs with all eight assigned outcomes held together."""
    if hashlib.sha256(base_bytes).hexdigest() != BASE_SEAL_SHA256:
        raise ValueError("The September base seal differs from the locked Phase 2b result")
    base = json.loads(base_bytes)
    task_ids = sorted({row["task"] for row in base["trials"]})
    if len(task_ids) != TASK_COUNT:
        raise ValueError("The base seal does not have exactly 100 distinct tasks")

    def task_metrics(summary: dict) -> np.ndarray:
        attempts = Counter(row["task"] for row in summary["trials"])
        if attempts != {task: ATTEMPTS for task in task_ids}:
            raise ValueError("The two arms did not complete the same eight assignments per task")
        wins = Counter(row["task"] for row in summary["trials"] if row["score"] == 1)
        return np.array([(wins[task] / ATTEMPTS, wins[task] > 0) for task in task_ids])

    base_results = task_metrics(base)
    sft_results = task_metrics(sft)
    differences = sft_results - base_results
    samples = np.random.default_rng(134).integers(0, TASK_COUNT, size=(10_000, TASK_COUNT))
    interval = np.quantile(differences[samples].mean(axis=1), (0.025, 0.975), axis=0)
    metrics = {}
    for index, metric in enumerate(("pass@1", "pass@8")):
        base_score = base_results[:, index].mean()
        sft_score = sft_results[:, index].mean()
        metrics[metric] = {
            "base_percent": 100 * base_score,
            "sft_percent": 100 * sft_score,
            "paired_gain_pp": 100 * differences[:, index].mean(),
            "paired_gain_ci95_pp": (100 * interval[:, index]).tolist(),
            "october_base_percent": 100 * OCTOBER_BASE[index],
            "october_sft_percent": 100 * OCTOBER_SFT[index],
            "october_gain_pp": 100 * (OCTOBER_SFT[index] - OCTOBER_BASE[index]),
            "base_gap_from_october_pp": 100 * (base_score - OCTOBER_BASE[index]),
            "sft_gap_from_october_pp": 100 * (sft_score - OCTOBER_SFT[index]),
        }
    return {
        "base_run_id": RUN_ID,
        "base_summary_sha256": BASE_SEAL_SHA256,
        "sft_run_id": sft["run_id"],
        "tasks": TASK_COUNT,
        "attempts_per_task": ATTEMPTS,
        "bootstrap_seed": 134,
        "bootstrap_resamples": len(samples),
        "metrics": metrics,
    }


def main() -> None:
    # The Internet-only task reaches the same regional bucket through public S3 ingress.
    os.environ["CW_S3_ENDPOINT"] = S3_ENDPOINT
    os.environ["AWS_ENDPOINT_URL"] = S3_ENDPOINT
    os.environ["FSSPEC_S3"] = json.dumps(fsspec_s3_conf(S3_ENDPOINT))
    configure_coreweave_s3()
    priority = priority_band_value("batch")
    root = StoragePath(ROOT)
    arm = os.environ.get("PHASE2B_ARM", "base")
    seed = int(os.environ.get("PHASE2B_SEED", "0"))
    size_env = os.environ.get("PHASE2B_SIZE", "").strip()
    size = int(size_env) if size_env else None
    if arm not in ("base", "sft", "timeout8x"):
        raise ValueError(f"Unknown Phase 2b arm: {arm!r}")
    sft_run_id = f"sftscale134-phase2b-sft-n{size}-seed{seed}-v1" if size is not None else f"sftscale134-phase2b-sft-seed{seed}-v1"
    run_id = {"base": RUN_ID, "sft": sft_run_id, "timeout8x": TIMEOUT_RUN}[arm]
    receipts = root / run_id
    base_spec = phase2_spec(StoragePath(PHASE2_ROOT), "base")
    model = stage_export(base_spec.model)
    if arm == "sft":
        export_name = f"october-swe-n{size}-seed-{seed}" if size is not None else f"october-swe-seed-{seed}"
        receipt = json.loads((root / f"exports/{export_name}/receipt.json").read_text())
        model = replace(model, name=run_id, location=receipt["export"], identity=receipt["export_id"])
    eos_ids = check_eos_metadata(model)
    spec = replace(
        base_spec,
        model=model,
        evals=(HarborDefinition("swe100-mini-swe-october", POLICY),),
        records_prefix=str(root),
        run_id=run_id,
        priority_band=priority,
    )
    batch = prepare_evaluation_batch(spec)
    (evaluation,) = batch.evaluations
    (receipts / "startup.json").write_text(
        json.dumps({"run_id": run_id, "model": model.identity, "output_dir": evaluation.identity.output_dir}) + "\n"
    )
    executor = cast(HarborExecutor, evaluation.executor)
    if arm == "sft":
        executor = with_submission_failures(executor)
    env_keys = (*executor.secret_env_keys, "HF_TOKEN")
    driver_env = {key: value for key in env_keys if (value := get_secret(key))}
    if not all(key in driver_env for key in executor.secret_env_keys):
        raise ValueError("Phase 2b requires its Daytona evaluation credential")
    if arm == "timeout8x":
        base, assignments = timeout_plan((root / RUN_ID / "summary.json").read_bytes(), BASE_SEAL_SHA256)
        output = StoragePath(evaluation.identity.output_dir)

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
            raise ValueError(f"The {arm} model did not stop at its expected September EOS token")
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
        if arm == "timeout8x":
            run_diagnostic(executor, session, driver_env, output, assignments)
        else:
            executor(session, evaluation.identity.output_dir, driver_env, backend_state=session.backend_state)

    if arm == "timeout8x":
        summary = score_diagnostic(executor, output, base, assignments)
        (receipts / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({key: value for key, value in summary.items() if key not in ("assignments", "trials")}))
        return
    summary = score_results(executor, evaluation.identity.output_dir, run_id)
    (receipts / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if arm == "sft":
        comparison = compare_arms((root / RUN_ID / "summary.json").read_bytes(), summary)
        (receipts / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print(json.dumps(comparison), flush=True)
    print(json.dumps({key: value for key, value in summary.items() if key != "trials"}), flush=True)


if __name__ == "__main__":
    main()
