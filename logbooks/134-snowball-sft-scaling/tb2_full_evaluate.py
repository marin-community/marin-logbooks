# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run and seal the full 89-task Terminal-Bench 2 cohort on EOS-repaired Phase 1 models."""

import argparse
import hashlib
import json
import socket
import subprocess
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import cast
from urllib.parse import urlsplit

from eos_probe import check_eos_metadata, stage_export, verify_eos
from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.driver_config import harbor_runtime_command, harbor_runtime_descriptor
from marin.evaluation.harbor.runner import HarborExecutor, validate_harbor_resume_root
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.runner import EndpointRoute
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from seal_evaluation import MODEL_LIMIT_ERRORS, POSITIVE_SIZES, TRIALS, read_seal, read_trial, scored_reward
from shellbox.backends.daytona.connection import DAYTONA_API_URL

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

ROOT = Path(__file__).parent
TB2_FULL_EOS_RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals-tb2-full-eos-v1"


def tb2_full_spec(traces: int) -> LaunchSpec:
    model = load_model_config(ROOT / f"model-n{traces}.yaml")
    return LaunchSpec(
        model=stage_export(model),
        evals=(HarborDefinition(name="tb2", config_path=ROOT / "harbor/tb2.yaml"),),
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=TB2_FULL_EOS_RECORDS,
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("batch"),
        max_concurrent=1,
        instances=1,
        seed=134,
        run_id=f"sftscale134-tb2-full-eos-n{traces}-v1",
        description="Snowball #134 full 89-task Terminal-Bench 2 (3 trials/task), EOS-repaired",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
    )


def seal_tb2_full(traces: int, *, inspect_only: bool = False) -> bool:
    """Seal full 89-task TB2 outcomes under #10197 rules (transport errors absent; >=90% valid)."""
    configure_coreweave_s3()
    records = StoragePath(TB2_FULL_EOS_RECORDS)
    destination = records / f"seals-v1/n{traces}.json"
    pointer = conditional_object(str(destination))
    existing = read_seal(destination)
    if existing is not None:
        payload = json.loads(existing.data)
        print(json.dumps({"seal": str(destination), "benchmarks": payload["benchmarks"]}), flush=True)
        return True

    cohorts = json.loads((ROOT / "cohorts.json").read_text())
    pins = json.loads((ROOT / "task-pins.json").read_text())
    eval_pins = json.loads((ROOT / "eval-pins.json").read_text())
    tb2_tasks = cohorts["tb2"]
    if len(tb2_tasks) != 89 or len(set(tb2_tasks)) != 89:
        raise ValueError(f"Expected 89 frozen TB2 tasks, found {len(tb2_tasks)}")

    batch = prepare_evaluation_batch(tb2_full_spec(traces))
    (evaluation,) = batch.evaluations
    executor = cast(HarborExecutor, evaluation.executor)
    assigned = TRIALS * len(tb2_tasks)

    pattern = f"sftscale134-tb2-full-eos-n{traces}-v1-tb2-*/results/harbor_jobs/*/lock.json"
    locks = list((records / pattern).glob())
    if not locks:
        print(json.dumps({"eligible": False, "seal": None, "tb2": {"assigned": assigned, "scored": 0, "state": "not_started"}}), flush=True)
        return False
    if len(locks) != 1:
        raise ValueError(f"Expected one Harbor lock for n{traces}/tb2: {locks}")

    lock_path = locks[0]
    job = lock_path.parent
    result_root = lock_path.parent.parent.parent
    runtime = harbor_runtime_descriptor()
    identity = executor.resume_identity.model_copy(update={"evaluator_identity": runtime})
    validate_harbor_resume_root(str(result_root), identity)

    lock_bytes = lock_path.read_bytes()
    expected_hash = {t["task_id"]: t["content_hash"].removeprefix("sha256:") for t in pins["tb2"]["tasks"]}
    found_pins = Counter(
        (t["task"]["name"], t["task"]["digest"].removeprefix("sha256:")) for t in json.loads(lock_bytes)["trials"]
    )
    if found_pins != {(task, expected_hash[task]): TRIALS for task in tb2_tasks}:
        raise ValueError(f"Frozen 89-task TB2 lock differs for n{traces}")

    paths = list((job / "*/result.json").glob())
    trials = defaultdict(list)
    names = set()
    errors: Counter[str] = Counter()
    model_limit_zeros: Counter[str] = Counter()
    no_verifier_zeros: Counter[str] = Counter()
    last_finished = None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, raw, fingerprint in pool.map(read_trial, paths):
            finished = raw.get("finished_at")
            if finished is None:
                continue
            if last_finished is None or finished > last_finished:
                last_finished = finished
            trial_name = raw["trial_name"]
            task_id = Path(raw["config"]["task"]["path"]).name
            agent = raw["agent_info"]
            if (
                task_id not in tb2_tasks
                or agent["name"] != "terminus-2"
                or agent["version"] != eval_pins["terminus2_version"]
                or trial_name != path.parent.name
                or trial_name in names
            ):
                raise ValueError(f"Unexpected or duplicate authoritative trial: {path}")
            names.add(trial_name)
            score, error = scored_reward(raw, executor.config.error_taxonomy)
            if error is not None:
                errors[error] += 1
            if error in MODEL_LIMIT_ERRORS and score == 0:
                model_limit_zeros[error] += 1
                if raw.get("verifier_result") is None:
                    no_verifier_zeros[error] += 1
            trials[task_id].append({"name": trial_name, "score": score, "source": str(path), "sha256": fingerprint})

    rows = []
    valid_scores = []
    for task, group in trials.items():
        if len(group) > TRIALS:
            raise ValueError(f"Too many authoritative results for tb2/{task}")
        for repeat, row in enumerate(sorted(group, key=lambda row: row["name"])):
            rows.append({**row, "traces": traces, "benchmark": "tb2", "task_id": task, "trial": repeat})
            if row["score"] is not None:
                valid_scores.append(row["score"])

    scored = len(valid_scores)
    coverage = {
        "tb2": {
            "assigned": assigned,
            "results": len(names),
            "scored": scored,
            "passes": sum(1 for s in valid_scores if s > 0),
            "score": fmean(valid_scores) if valid_scores else None,
            "latest_finished_at": last_finished,
            "coverage": scored / assigned,
            "error_counts": dict(errors),
            "agent_limit_zeros": {error: model_limit_zeros[error] for error in MODEL_LIMIT_ERRORS},
            "agent_limit_zeros_without_verifier": {error: no_verifier_zeros[error] for error in MODEL_LIMIT_ERRORS},
            "lock": str(lock_path),
            "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
            "record": str(result_root.parent / "record.json"),
        }
    }
    eligible = scored * 10 >= 9 * assigned
    if eligible and not inspect_only:
        payload = {
            "traces": traces,
            "runtime": runtime,
            "min_coverage": 0.9,
            "sealed_at": datetime.now(UTC).isoformat(),
            "benchmarks": coverage,
            "trials": sorted(rows, key=lambda row: (row["benchmark"], row["task_id"], row["trial"])),
        }
        pointer.write((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode(), expected_version=None)
    print(
        json.dumps(
            {
                "eligible": eligible,
                "seal": str(destination) if eligible and not inspect_only else None,
                "benchmarks": coverage,
            }
        ),
        flush=True,
    )
    return eligible


def run(traces: int) -> None:
    configure_coreweave_s3()
    spec = tb2_full_spec(traces)
    check_eos_metadata(spec.model)
    subprocess.run(harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check"), check=True)

    batch = prepare_evaluation_batch(spec)
    batch = replace(
        batch,
        evaluations=tuple(replace(evaluation, endpoint_route=EndpointRoute.DIRECT) for evaluation in batch.evaluations),
    )
    for name in batch.secret_env:
        require_secret(name)
    socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)

    probe = partial(verify_eos, spec.model, StoragePath(TB2_FULL_EOS_RECORDS) / f"probes/n{traces}.json")
    eval_error: BaseException | None = None
    try:
        run_evaluation_group(batch, candidate_preflight=probe)
    except BaseException as exc:
        eval_error = exc
        traceback.print_exc()
    finally:
        receipt = {
            "traces": traces,
            "group_id": batch.group_id,
            "records": {
                e.identity.eval_ref.name: f"{TB2_FULL_EOS_RECORDS}/{e.identity.run_id}/record.json"
                for e in batch.evaluations
            },
        }
        try:
            (StoragePath(TB2_FULL_EOS_RECORDS) / f"receipts/n{traces}.json").write_text(json.dumps(receipt, indent=2))
            print(json.dumps(receipt), flush=True)
            seal_tb2_full(traces, inspect_only=False)
        except Exception:
            if eval_error is None:
                raise
            traceback.print_exc()
    if eval_error is not None:
        raise eval_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=int, choices=POSITIVE_SIZES, required=True)
    parser.add_argument("--seal-only", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if args.seal_only or args.inspect_only:
        seal_tb2_full(args.traces, inspect_only=args.inspect_only)
    else:
        run(args.traces)
