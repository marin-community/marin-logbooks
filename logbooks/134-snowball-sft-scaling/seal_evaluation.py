# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze scoreable Harbor outcomes under the December 13 coverage amendment."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from botocore.exceptions import ClientError
from evaluate import EOS_RECORDS, EOS_TB_TASKS, eos_tb_policy, phase1_spec
from iris.client.client import iris_ctx
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.harbor.driver_config import HarborErrorTaxonomy, harbor_runtime_command, harbor_runtime_descriptor
from marin.evaluation.harbor.failures import harbor_exception_type
from marin.evaluation.harbor.runner import HarborExecutor, validate_harbor_resume_root
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.conditional_object import VersionedBytes, conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.task_errors import AGENT_TIMEOUT_ERROR, CONTEXT_LENGTH_EXCEEDED_ERROR

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch

ROOT = Path("logbooks/134-snowball-sft-scaling")
RECORDS = "s3://marin-rno2a/marin/experiments/sftscale134/evals"
RUNTIME = "harbor @ vendor/harbor#tree=c609798c9a"
BASELINE_END = datetime(2026, 12, 13, 13, 49, 6, tzinfo=UTC)
BASELINE_SCORED = {"swe100": 297, "tb2": 250, "bfcl": 369, "aime": 179}
MODEL_LIMIT_ERRORS = (AGENT_TIMEOUT_ERROR, CONTEXT_LENGTH_EXCEEDED_ERROR)
TRIALS = 3
POSITIVE_SIZES = (1000, 3162, 10000, 31623, 94334)
INSPECTION_SECONDS = 570


def scored_reward(raw: dict, taxonomy: HarborErrorTaxonomy) -> tuple[float | None, str | None]:
    """Preserve agent-limit verdicts and distinguish ungraded infrastructure from model zeros."""
    info = raw.get("exception_info")
    error = (
        harbor_exception_type(info.get("exception_type") or "unnamed", info.get("exception_message")) if info else None
    )
    verifier = raw.get("verifier_result")
    if error not in MODEL_LIMIT_ERRORS and error not in taxonomy.agent:
        if verifier is None or (error is not None and error not in taxonomy.passthrough):
            return None, error
    reward = ((verifier or {}).get("rewards") or {}).get("reward", 0)
    if type(reward) not in (int, float) or not 0 <= reward <= 1:
        raise ValueError(f"Invalid reward for {raw['trial_name']}")
    return float(reward), error


def read_trial(path: StoragePath) -> tuple[StoragePath, dict, str]:
    """Read and hash the exact authoritative result used for the seal."""
    payload = path.read_bytes()
    return path, json.loads(payload), hashlib.sha256(payload).hexdigest()


def read_seal(path: StoragePath) -> VersionedBytes | None:
    try:
        return conditional_object(str(path)).read()
    except (ClientError, PermissionError) as exc:
        exc.add_note(f"Reading immutable score seal {path}")
        raise


def seal(traces: int, *, inspect_only: bool, repaired_runtime: str | None = None) -> bool:
    configure_coreweave_s3()
    if repaired_runtime is None and harbor_runtime_descriptor() != RUNTIME:
        raise ValueError("Seal from the frozen v7 workspace")
    records = StoragePath(EOS_RECORDS if repaired_runtime else RECORDS)
    runtime = repaired_runtime or RUNTIME
    destination = records / f"seals-v1/n{traces}.json"
    pointer = conditional_object(str(destination))
    existing = read_seal(destination)
    if existing is not None:
        payload = json.loads(existing.data)
        print(json.dumps({"seal": str(destination), "benchmarks": payload["benchmarks"]}))
        return True

    cohorts = json.loads((ROOT / "cohorts.json").read_text())
    pins = json.loads((ROOT / "task-pins.json").read_text())
    eval_pins = json.loads((ROOT / "eval-pins.json").read_text())
    if repaired_runtime:
        cohorts["tb2"] = list(EOS_TB_TASKS)
        with TemporaryDirectory(prefix="sftscale134-seal-") as directory:
            batch = prepare_evaluation_batch(phase1_spec(traces, repaired_tb=eos_tb_policy(Path(directory))))
    else:
        batch = prepare_evaluation_batch(
            LaunchSpec(
                model=load_model_config(ROOT / f"model-n{traces}.yaml"),
                evals=tuple(HarborDefinition(name=name, config_path=ROOT / f"harbor/{name}.yaml") for name in cohorts),
                platform=Platform.GPU,
                accelerator="H100x8",
                limit=None,
                records_prefix=RECORDS,
                submission_cluster="cw-rno2a",
                federated_cluster="cw-rno2a",
                priority_band=priority_band_value("batch" if traces else "interactive"),
                max_concurrent=1,
                instances=1,
                seed=134,
                run_id=f"sftscale134-n{traces}-v1",
            )
        )
    coverage = {}
    rows = []
    for evaluation in batch.evaluations:
        benchmark = evaluation.identity.eval_ref.name
        executor = cast(HarborExecutor, evaluation.executor)
        result_root = StoragePath(evaluation.identity.output_dir)
        assigned = TRIALS * len(cohorts[benchmark])
        if repaired_runtime:
            pattern = f"sftscale134-n{traces}-eos-v1-{benchmark}-*/results/harbor_jobs/*/lock.json"
            # Exclude aborted v3 mismatched-hash run dir so n1000 seals against the authoritative v2/v4 archive.
            locks = [
                lock
                for lock in (records / pattern).glob()
                if "sftscale134-n1000-eos-v1-swe100-3495a699c3065f0798a770b22cd284e0" not in str(lock)
            ]
            if locks:
                result_root = locks[0].parent.parent.parent
        else:
            locks = list((result_root / "harbor_jobs/*/lock.json").glob())
        if not locks:
            coverage[benchmark] = {"assigned": assigned, "scored": 0, "state": "not_started"}
            continue
        if len(locks) != 1:
            raise ValueError(f"Expected one Harbor lock for n{traces}/{benchmark}: {locks}")
        lock_path = locks[0]
        job = lock_path.parent
        identity = executor.resume_identity.model_copy(update={"evaluator_identity": runtime})
        validate_harbor_resume_root(str(result_root), identity)
        lock_bytes = lock_path.read_bytes()
        expected_hash = {t["task_id"]: t["content_hash"].removeprefix("sha256:") for t in pins[benchmark]["tasks"]}
        found_pins = Counter(
            (t["task"]["name"], t["task"]["digest"].removeprefix("sha256:")) for t in json.loads(lock_bytes)["trials"]
        )
        if found_pins != {(task, expected_hash[task]): TRIALS for task in cohorts[benchmark]}:
            raise ValueError(f"Frozen task lock differs for n{traces}/{benchmark}")

        paths = list((job / "*/result.json").glob())
        if traces == 0:
            backups = records / "recovery-audit/sftscale134-n0-recovery-v1" / job.name
            originals = {path.parent.name: path for path in (backups / "*/result.json").glob()}
            paths = [path for path in paths if path.parent.name not in originals] + list(originals.values())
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
                if traces == 0:
                    finish_time = datetime.fromisoformat(finished)
                    if (finish_time if finish_time.tzinfo else finish_time.replace(tzinfo=UTC)) > BASELINE_END:
                        continue
                trial_name = raw["trial_name"]
                task_id = Path(raw["config"]["task"]["path"]).name
                agent = raw["agent_info"]
                if (
                    task_id not in cohorts[benchmark]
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
        scored = sum(row["score"] is not None for group in trials.values() for row in group)
        if traces == 0 and (len(names) != assigned or scored != BASELINE_SCORED[benchmark]):
            raise ValueError(f"Baseline first pass does not reconcile for {benchmark}: {len(names)}/{scored}")
        for task, group in trials.items():
            if len(group) > TRIALS:
                raise ValueError(f"Too many authoritative results for {benchmark}/{task}")
            for repeat, row in enumerate(sorted(group, key=lambda row: row["name"])):
                rows.append({**row, "traces": traces, "benchmark": benchmark, "task_id": task, "trial": repeat})
        coverage[benchmark] = {
            "assigned": assigned,
            "results": len(names),
            "scored": scored,
            "latest_finished_at": last_finished,
            "coverage": scored / assigned,
            "error_counts": dict(errors),
            "agent_limit_zeros": {error: model_limit_zeros[error] for error in MODEL_LIMIT_ERRORS},
            "agent_limit_zeros_without_verifier": {error: no_verifier_zeros[error] for error in MODEL_LIMIT_ERRORS},
            "lock": str(lock_path),
            "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
            "record": str(result_root.parent / "record.json"),
        }
    eligible = sum(point["scored"] for point in coverage.values()) * 10 >= 9 * sum(
        point["assigned"] for point in coverage.values()
    )
    if eligible and not inspect_only:
        payload = {
            "traces": traces,
            "runtime": runtime,
            "min_coverage": 0.9,
            "sealed_at": datetime.now(UTC).isoformat(),
            "first_pass_finished_before": BASELINE_END.isoformat() if traces == 0 else None,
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


def watch(
    repaired_runtime: str | None = None,
    *,
    doses: tuple[int, ...] = POSITIVE_SIZES,
    batch_root_version: str = "v1",
) -> None:
    """Inspect BATCH evaluations in-region and seal each eligible model once."""
    configure_coreweave_s3()
    ctx = iris_ctx()
    assert ctx.job_id is not None and ctx.client is not None
    records = StoragePath(EOS_RECORDS if repaired_runtime else RECORDS)
    cohorts = json.loads((ROOT / "cohorts.json").read_text())
    version = "eos-v1" if repaired_runtime else "v1"
    if repaired_runtime:
        cohorts["tb2"] = list(EOS_TB_TASKS)
    batch_suffix = f"batch-eos-{batch_root_version}" if repaired_runtime else f"batch-{batch_root_version}"
    remaining = set(doses)
    unsealed = []
    observed: dict[int, dict[str, int]] = {}
    while remaining:
        active = set(map(str, ctx.client.active_job_names_for_prefix(f"/{ctx.job_id.user}/sftscale134-eval-")))
        usage = subprocess.run(
            harbor_runtime_command(
                Path("lib/shellbox/src/shellbox/backends/daytona/usage_cli.py"),
                "--api-key-env",
                "DAYTONA_EVAL_API_KEY",
                "--json",
            ),
            check=False,
        )
        if usage.returncode:
            print(json.dumps({"daytona_usage_exit": usage.returncode}), flush=True)
        for traces in sorted(remaining):
            if read_seal(records / f"seals-v1/n{traces}.json") is not None:
                remaining.remove(traces)
                continue
            counts = {
                name: len(
                    (records / f"sftscale134-n{traces}-{version}-{name}-*/results/harbor_jobs/*/*/result.json").glob()
                )
                for name in cohorts
            }
            root = f"/{ctx.job_id.user}/sftscale134-eval-n{traces}"
            live = f"{root}-{batch_suffix}" in active or (not repaired_runtime and f"{root}-controls-v1" in active)
            print(
                json.dumps(
                    {"observed_at": datetime.now(UTC).isoformat(), "traces": traces, "live": live, "results": counts}
                ),
                flush=True,
            )
            candidate = sum(counts.values()) * 10 >= sum(map(len, cohorts.values())) * TRIALS * 9
            if (candidate or not live) and seal(traces, inspect_only=False, repaired_runtime=repaired_runtime):
                remaining.remove(traces)
            elif not live:
                remaining.remove(traces)
                unsealed.append(traces)
            elif not candidate and counts != observed.get(traces):
                seal(traces, inspect_only=True, repaired_runtime=repaired_runtime)
                observed[traces] = counts
        if remaining:
            time.sleep(INSPECTION_SECONDS)
    if unsealed:
        raise ValueError(f"Terminal models below the scoring threshold: {unsealed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--traces", type=int, choices=(0, *POSITIVE_SIZES))
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--repaired-runtime")
    parser.add_argument("--watch-traces", type=int, choices=POSITIVE_SIZES, nargs="+")
    parser.add_argument("--batch-root-version", default="v1")
    args = parser.parse_args()
    if args.watch:
        watch(
            args.repaired_runtime,
            doses=tuple(args.watch_traces or POSITIVE_SIZES),
            batch_root_version=args.batch_root_version,
        )
    else:
        seal(args.traces, inspect_only=args.inspect_only, repaired_runtime=args.repaired_runtime)
