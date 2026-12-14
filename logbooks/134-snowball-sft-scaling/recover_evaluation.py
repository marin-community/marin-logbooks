# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Resume known unscored trials from the immutable v7 evaluation workspace.

Submit this archived program as a Python command string from the clean v7
checkout. Its orchestration source stays outside that checkout so the matched
Harbor runtime identity remains unchanged. Plan mode performs read-only checks.
"""

import argparse
import hashlib
import json
import logging
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from eos_probe import check_eos_metadata
from fray.types import JobTags
from iris.client.client import iris_ctx
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.driver_config import harbor_runtime_command, harbor_runtime_descriptor
from marin.evaluation.harbor.runner import _UNKNOWN_ERROR_PREFIX, HarborExecutor, _attempted_trials, _read_trial
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.runner import EndpointRoute, EvaluationBatch
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DAYTONA_API_URL

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

ROOT = Path("logbooks/134-snowball-sft-scaling")
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals"
BENCHMARKS = ("swe100", "tb2", "bfcl", "aime")
RUNTIME = "harbor @ vendor/harbor#tree=c609798c9a"
LOGGER = logging.getLogger(__name__)


def original_spec(traces: int) -> LaunchSpec:
    """Reconstruct the frozen evaluate.py launch without changing its settings."""
    return LaunchSpec(
        model=load_model_config(ROOT / f"model-n{traces}.yaml"),
        evals=tuple(HarborDefinition(name=name, config_path=ROOT / f"harbor/{name}.yaml") for name in BENCHMARKS),
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=RECORDS,
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("interactive"),
        max_concurrent=1,
        instances=1,
        seed=134,
        run_id=f"sftscale134-n{traces}-v1",
        description="Snowball within-size SFT scaling; frozen Terminus-2 and three trials per task",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
    )


def trial_inventory(batch: EvaluationBatch) -> tuple[list[dict], list[StoragePath]]:
    """Read authoritative results and identify the trials canonical recovery removes."""
    inventory = []
    retry_directories = []
    for evaluation in batch.evaluations:
        executor = cast(HarborExecutor, evaluation.executor)
        jobs = list((StoragePath(evaluation.identity.output_dir) / "harbor_jobs/*/lock.json").glob())
        if len(jobs) != 1:
            raise ValueError(f"Expected one existing Harbor lock for {evaluation.identity.eval_ref.name}")
        job_dir = jobs[0].parent
        files = list((job_dir / "*/result.json").glob())
        scored = 0
        retry_names = []
        unknown_names = []
        for path in files:
            try:
                trial = _read_trial(path, executor.config.error_taxonomy)
            except json.JSONDecodeError:
                retry_directories.append(path.parent)
                retry_names.append(path.parent.name)
                continue
            if trial.scored:
                scored += 1
            elif (trial.error or {}).get("type", "").startswith(_UNKNOWN_ERROR_PREFIX):
                unknown_names.append(path.parent.name)
            else:
                retry_directories.append(path.parent)
                retry_names.append(path.parent.name)
        inventory.append(
            {
                "benchmark": evaluation.identity.eval_ref.name,
                "results_path": evaluation.identity.output_dir,
                "planned": _attempted_trials(job_dir),
                "found": len(files),
                "scored": scored,
                "retry_trials": retry_names,
                "preserved_unknown_trials": unknown_names,
            }
        )
    return inventory, retry_directories


def recover(traces: int, benchmarks: list[str], recovery_id: str, mode: str) -> None:
    configure_coreweave_s3()
    program = sys.orig_argv[sys.orig_argv.index("-c") + 1]
    program_sha256 = hashlib.sha256(program.encode()).hexdigest()
    if harbor_runtime_descriptor() != RUNTIME:
        raise ValueError("Execute the command from the unchanged v7 workspace (tree c609798c9a)")
    if len(set(benchmarks)) != len(benchmarks):
        raise ValueError("Each benchmark may appear only once")
    subprocess.run(harbor_runtime_command(ROOT / "freeze_cohorts.py", "--check"), check=True)
    spec = original_spec(traces)
    original = prepare_evaluation_batch(spec)
    original_by_name = {evaluation.identity.eval_ref.name: evaluation for evaluation in original.evaluations}
    group_id = f"sftscale134-n{traces}-recovery-{recovery_id}"
    batches = []
    for name in benchmarks:
        definition = next(definition for definition in spec.evals if definition.name == name)
        batches.append(
            prepare_evaluation_batch(
                replace(
                    spec,
                    evals=(definition,),
                    run_id=group_id,
                    resume_results_path=original_by_name[name].identity.output_dir,
                    retry_unscored_harbor_trials=True,
                )
            )
        )
    batch = replace(
        original,
        group_id=group_id,
        evaluations=tuple(
            replace(evaluation, endpoint_route=EndpointRoute.DIRECT)
            for part in batches
            for evaluation in part.evaluations
        ),
    )
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    active = [
        str(job)
        for job in context.client.active_job_names_for_prefix(f"/{context.job_id.user}/sftscale134-eval-")
        if job != context.job_id
    ]
    before, retry_directories = trial_inventory(batch)
    LOGGER.info(
        "Recovery plan: %s",
        json.dumps(
            {"group_id": group_id, "orchestration_sha256": program_sha256, "active_other_jobs": active, "trials": before}
        ),
    )
    if mode == "plan":
        return
    check_eos_metadata(batch.model)
    if active:
        raise ValueError(f"Wait for all previous evaluation drivers and serving jobs to stop: {active}")
    for name in batch.secret_env:
        require_secret(name)
    socket.getaddrinfo(urlsplit(DAYTONA_API_URL).hostname, 443, type=socket.SOCK_STREAM)
    audit_root = StoragePath(RECORDS) / "recovery-audit" / group_id
    for directory in retry_directories:
        destination = audit_root / directory.parent.name / directory.name
        copy(str(directory), str(destination), recursive=True, no_clobber=True)
        if (destination / "result.json").read_text() != (directory / "result.json").read_text():
            raise ValueError(f"Failed-trial result backup differs: {directory}")
    (audit_root / "plan.json").write_text(
        json.dumps(
            {"runtime": RUNTIME, "group_id": group_id, "orchestration_sha256": program_sha256, "trials": before},
            indent=2,
        )
    )
    (audit_root / "orchestration.py").write_text(program)
    try:
        run_evaluation_group(batch)
    finally:
        # A preserved unknown result can fail the batch after other trials recover.
        # Keep the new records and coverage audit even when that failure propagates.
        receipt_path = StoragePath(RECORDS) / f"receipts/n{traces}.json"
        receipt = (
            json.loads(receipt_path.read_text())
            if receipt_path.exists()
            else {
                "traces": traces,
                "group_id": original.group_id,
                "records": {
                    name: f"{RECORDS}/{evaluation.identity.run_id}/record.json"
                    for name, evaluation in original_by_name.items()
                },
            }
        )
        for evaluation in batch.evaluations:
            record_path = StoragePath(RECORDS) / evaluation.identity.run_id / "record.json"
            if record_path.exists():
                receipt["records"][evaluation.identity.eval_ref.name] = str(record_path)
        receipt.setdefault("recoveries", []).append(
            {"group_id": group_id, "benchmarks": benchmarks, "runtime": RUNTIME, "orchestration_sha256": program_sha256}
        )
        receipt_path.write_text(json.dumps(receipt, indent=2))
        after, _ = trial_inventory(batch)
        (audit_root / "completion.json").write_text(json.dumps(after, indent=2))
    if any(row["planned"] is None or row["found"] != row["planned"] or row["scored"] != row["planned"] for row in after):
        raise ValueError("Recovery has not produced a complete scoreable grid; inspect the preserved outcomes")
    LOGGER.info("Recovery complete: %s", json.dumps(after))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=int, choices=(0, 1000, 3162, 10000, 31623, 94334), required=True)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, required=True)
    parser.add_argument("--recovery-id", required=True)
    parser.add_argument("--mode", choices=("plan", "recover"), required=True)
    args = parser.parse_args()
    recover(args.traces, args.benchmarks, args.recovery_id, args.mode)
