# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal the paired September SWE scores and estimate pass@1 and pass@8."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
from iris.client.client import iris_ctx
from marin.evaluation.harbor.driver_config import harbor_runtime_descriptor
from marin.evaluation.harbor.runner import HarborExecutor, validate_harbor_resume_root
from phase2_evaluate import LANE, V4_EVALS, launch_spec
from phase2_inputs import ROOT
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from seal_evaluation import MODEL_LIMIT_ERRORS, read_trial, scored_reward

from experiments.evaluation.launch import prepare_evaluation_batch

ARMS = ("base", "sft")
TRIALS = 8
SEAL_FRACTION = 0.90
INSPECTION_SECONDS = 570
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 134
BENCHMARK = "swe100"
HEADLINE = {"pass@1": [0.193, 0.628], "pass@8": [0.484, 0.790]}


def pass_at_k(scored: int, successes: int, k: int) -> float:
    return 1.0 - math.comb(scored - successes, k) / math.comb(scored, k)


def summarize(task_ids: list[str], scores: dict[str, dict[str, list[int]]]) -> dict:
    """Use matched tasks for point estimates and bound missing trials over the assigned cohort."""
    estimates = {}
    for k in (1, TRIALS):
        matched = []
        bounds = []
        for task_id in task_ids:
            groups = [scores[arm].get(task_id, []) for arm in ARMS]
            counts = [(len(group), sum(group)) for group in groups]
            if all(n >= k for n, _ in counts):
                matched.append([pass_at_k(n, c, k) for n, c in counts])
            bounds.append([[pass_at_k(TRIALS, c, k), pass_at_k(TRIALS, c + TRIALS - n, k)] for n, c in counts])
        bound = np.mean(bounds, axis=0)
        label = f"pass@{k}"
        point = {
            "assigned_tasks": len(task_ids),
            "paired_tasks": len(matched),
            "reported_reference": dict(zip(ARMS, HEADLINE[label], strict=True)),
            "assigned_trial_bounds": {
                **dict(zip(ARMS, bound.tolist(), strict=True)),
                "gain": [float(bound[1, 0] - bound[0, 1]), float(bound[1, 1] - bound[0, 0])],
            },
            "paired_estimate": None,
        }
        if matched:
            paired = np.asarray(matched)
            values = np.column_stack((paired, paired[:, 1] - paired[:, 0]))
            bootstrap = np.random.default_rng(BOOTSTRAP_SEED).integers(len(matched), size=(BOOTSTRAPS, len(matched)))
            ci = np.quantile(values[bootstrap].mean(axis=1), [0.025, 0.975], axis=0).T
            point["paired_estimate"] = {
                name: {"value": float(value), "ci95": limits.tolist()}
                for name, value, limits in zip((*ARMS, "gain"), values.mean(axis=0), ci, strict=True)
            }
        estimates[label] = point
    return estimates


def seal(
    root: StoragePath,
    arm: str,
    pins: dict[str, str],
    *,
    result_root_override: str | None = None,
) -> dict | None:
    assigned = len(pins) * TRIALS
    destination = root / V4_EVALS / f"seals/{arm}.json"
    pointer = conditional_object(str(destination))
    if existing := pointer.read():
        payload = json.loads(existing.data)
        if (
            payload["arm"] != arm
            or payload["runtime"] != harbor_runtime_descriptor()
            or payload["assigned"] != assigned
            or payload["scored"] / assigned < SEAL_FRACTION
        ):
            raise ValueError(f"Unexpected Phase 2 seal identity: {destination}")
        return payload

    (evaluation,) = prepare_evaluation_batch(launch_spec(root, arm, version="v4")).evaluations
    executor = cast(HarborExecutor, evaluation.executor)
    result_root = StoragePath(result_root_override or evaluation.identity.output_dir)
    locks = (result_root / "harbor_jobs/*/lock.json").glob()
    if not locks:
        return None
    (lock,) = locks
    if result_root_override is None:
        validate_harbor_resume_root(str(result_root), executor.resume_identity)
    lock_bytes = lock.read_bytes()
    task_counts = Counter(
        (trial["task"]["name"], trial["task"]["digest"].removeprefix("sha256:"))
        for trial in json.loads(lock_bytes)["trials"]
    )
    if task_counts != {(task, digest): TRIALS for task, digest in pins.items()}:
        raise ValueError(f"Phase 2 task lock differs from the pinned cohort: {lock}")

    model_limit_zeros: Counter[str] = Counter()
    absent: Counter[str] = Counter()
    observed: Counter[str] = Counter()
    unknown_details: list[dict] = []
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, raw, digest in pool.map(read_trial, (lock.parent / "*/result.json").glob()):
            if not raw.get("finished_at"):
                continue
            task = Path(raw["config"]["task"]["path"]).name
            if (
                task not in pins
                or raw["trial_name"] != path.parent.name
                or raw["agent_info"]["name"] != "mini-swe-agent"
                or raw["agent_info"]["version"] != "2.1.0"
            ):
                raise ValueError(f"Unexpected September Harbor trial identity: {path}")
            observed[task] += 1
            if observed[task] > TRIALS:
                raise ValueError(f"More than eight assigned attempts found for {task}")
            score, error = scored_reward(raw, executor.config.error_taxonomy)
            if score not in (None, 0, 1):
                raise ValueError(f"Expected a binary SWE verdict: {path}")
            if error in MODEL_LIMIT_ERRORS and score == 0:
                model_limit_zeros[error] += 1
            if score is None:
                absent[error or "NoVerifierResult"] += 1
                if error and error not in executor.config.error_taxonomy.infrastructure:
                    unknown_details.append(
                        {"trial": raw["trial_name"], "error": error, "exception_info": raw.get("exception_info")}
                    )
            rows.append({"task_id": task, "score": score, "error": error, "source": str(path), "sha256": digest})
    scored = sum(row["score"] is not None for row in rows)
    print(
        json.dumps(
            {
                "arm": arm,
                "assigned": assigned,
                "scored": scored,
                "agent_limit_zeros": model_limit_zeros,
                "infra_absent": absent,
                "unknown_error_details": unknown_details,
            }
        ),
        flush=True,
    )
    if scored / assigned < SEAL_FRACTION:
        return None
    result = {
        "arm": arm,
        "runtime": harbor_runtime_descriptor(),
        "sealed_at": datetime.now(UTC).isoformat(),
        "assigned": assigned,
        "scored": scored,
        "agent_limit_zeros": {name: model_limit_zeros[name] for name in MODEL_LIMIT_ERRORS},
        "infra_absent": dict(absent),
        "lock": str(lock),
        "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "trials": rows,
    }
    pointer.write((json.dumps(result, indent=2) + "\n").encode(), expected_version=None)
    return result


def main(eval_version: str = "v4", result_roots: dict[str, str | None] | None = None) -> None:
    configure_coreweave_s3()
    root = StoragePath(ROOT)
    records = json.loads((LANE / "task-pins.json").read_text())[BENCHMARK]["tasks"]
    pins = {row["task_id"]: row["content_hash"].removeprefix("sha256:") for row in records}
    if len(pins) != 100:
        raise ValueError("Phase 2 requires 100 distinct pinned SWE-bench Verified tasks")
    context = iris_ctx()
    assert context.job_id is not None and context.client is not None
    overrides = result_roots or {}
    sealed = {}
    while len(sealed) < len(ARMS):
        for arm in ARMS:
            if arm in sealed:
                continue
            payload = seal(root, arm, pins, result_root_override=overrides.get(arm))
            if payload is not None:
                sealed[arm] = payload
                continue
            job = f"/{context.job_id.user}/sftscale134-phase2-eval-{arm}-{eval_version}"
            if job not in set(map(str, context.client.active_job_names_for_prefix(job))):
                payload = seal(root, arm, pins, result_root_override=overrides.get(arm))
                if payload is None:
                    raise RuntimeError(f"Phase 2 evaluation {job} ended below the sealing threshold")
                sealed[arm] = payload
        if len(sealed) < len(ARMS):
            time.sleep(INSPECTION_SECONDS)

    arm_scores = {}
    for arm, payload in sealed.items():
        grouped = defaultdict(list)
        for trial in payload["trials"]:
            if trial["score"] is not None:
                grouped[trial["task_id"]].append(int(trial["score"]))
        arm_scores[arm] = dict(grouped)
    summary = {
        "coverage": {
            arm: {key: value for key, value in payload.items() if key != "trials"} for arm, payload in sealed.items()
        },
        "metrics": summarize(sorted(pins), arm_scores),
    }
    output = json.dumps(summary, indent=2, allow_nan=False)
    (root / V4_EVALS / "summary.json").write_text(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-version", default="v4")
    parser.add_argument("--result-root-base", default=None)
    parser.add_argument("--result-root-sft", default=None)
    args = parser.parse_args()
    main(
        eval_version=args.eval_version,
        result_roots={"base": args.result_root_base, "sft": args.result_root_sft},
    )
