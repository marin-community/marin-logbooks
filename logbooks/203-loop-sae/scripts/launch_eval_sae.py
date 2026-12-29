# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluation launcher for loop-sae (Arm F1, #203) under /benfeuer/loopsae-eval-*.

Uses Marin's production curated eval stack with BF16 Mochi SFT2 (TP1/DP16/EP16,
FULL_AND_PIECEWISE CUDA graphs ON, cw-us-east-08a, BATCH, isolated secrets).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from fray.types import JobTags
from iris.cli.connect import open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from marin.evaluation.eval_env import EVAL_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import load_model_config
from rigging.config_discovery import find_project_root
from rigging.secrets import SecretBehavior

from experiments.evaluation.cli import _print_plan
from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.launch import (
    EVALUATION_CONTROLLER_CLUSTER,
    LaunchSpec,
    _job_description,
    _launch_provenance,
    _launch_user,
    build_evaluation_batch,
    run_evaluation_group,
)

DEFAULT_MODEL_YAML = Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "configs" / "Mochi-SFT2-step404731.yaml"
DEFAULT_EVAL_YAML = Path(__file__).resolve().parent.parent / "configs" / "evaluations_stratified_screen.yaml"
DEFAULT_CHECKPOINT_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/evals/v1"
DEFAULT_ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/203"


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch loop-sae Arm F1 evaluation under /benfeuer/loopsae-eval-.")
    parser.add_argument("--arm-name", required=True, help="Must start with armF1-, e.g. armF1-jrelu-v2")
    parser.add_argument("--checkpoint-s3", default=DEFAULT_CHECKPOINT_S3)
    parser.add_argument(
        "--evals",
        default="genomeqa,arc-agi-2,ifbench,gpqa-diamond,livecodebench,pdbthink",
        help="Comma-separated benchmark names",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max items override (omit for stratified YAML)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-tag", default="s0")
    parser.add_argument("--max-concurrent", type=int, default=6)
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--model-yaml", type=Path, default=DEFAULT_MODEL_YAML)
    parser.add_argument("--eval-yaml", type=Path, default=DEFAULT_EVAL_YAML)
    parser.add_argument("--secret-ref", action="append", default=[])
    parser.add_argument("--description", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.arm_name.startswith("armF1"):
        raise SystemExit(f"--arm-name must start with 'armF1' for vllm_server hook staging, got {args.arm_name!r}")

    base_model = load_model_config(args.model_yaml)
    arm_slug = f"{args.arm_name}-{args.run_tag}" if args.run_tag else args.arm_name
    arm_model = replace(
        base_model,
        name=f"mochi-sft2-{arm_slug}",
        location=args.checkpoint_s3.rstrip("/"),
    )

    configured = load_evaluations(args.eval_yaml)
    wanted = [x.strip() for x in args.evals.split(",") if x.strip()]
    by_name = {entry.name: entry for entry in configured}
    missing = [w for w in wanted if w not in by_name]
    if missing:
        raise SystemExit(f"Unknown evaluations in {args.eval_yaml}: {missing}")
    selected_evals = tuple(by_name[w] for w in wanted)

    desc = args.description or f"loop-sae {arm_slug} ({args.evals}, limit={args.limit}, seed={args.seed})"
    spec = LaunchSpec(
        model=arm_model,
        evals=selected_evals,
        platform=Platform.GPU,
        accelerator=None,
        limit=args.limit,
        max_concurrent=args.max_concurrent,
        instances=1,
        seed=args.seed,
        records_prefix=args.records_prefix,
        submission_cluster=EVALUATION_CONTROLLER_CLUSTER,
        federated_cluster="cw-us-east-08a",
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        version="loop-sae",
        description=desc,
        tags=JobTags(category="evaluation", gh_issue=DEFAULT_ISSUE_URL),
        run_ids={w: f"loopsae-{arm_slug}-{w}" for w in wanted},
        secret_refs=tuple(args.secret_ref),
    )

    batch = build_evaluation_batch(spec, _launch_provenance(), _launch_user())
    _print_plan(spec, batch)
    if args.dry_run:
        return 0

    job_name = f"loopsae-eval-{arm_slug}"
    constraints = [
        Constraint.create(
            key=CLUSTER_CONSTRAINT_KEY,
            op=ConstraintOp.EQ,
            value="cw-us-east-08a",
        )
    ]
    launch_env = env_vars_from_keys(EVAL_ENV_KEYS)
    launch_env.pop("MARIN_PREFIX", None)

    with open_iris_client(cluster_name=EVALUATION_CONTROLLER_CLUSTER, workspace=find_project_root()) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_callable(run_evaluation_group, batch),
            name=job_name,
            resources=ResourceSpec(cpu=4.0, memory="8g", disk="16g"),
            environment=EnvironmentSpec(
                env_vars=launch_env,
                secrets={},
                secret_behavior=SecretBehavior.ISOLATE,
                secret_refs=batch.secret_refs,
            ),
            constraints=constraints,
            egress_allow=batch.egress_allow,
            max_retries_failure=0,
            priority_band=job_pb2.PRIORITY_BAND_BATCH,
            tags=job_pb2.JobTags(
                category=JobCategory.EVALUATION,
                gh_issue=DEFAULT_ISSUE_URL,
            ),
            description=_job_description(batch.description),
        )
        print(f"Submitted Iris job: {job.job_id}", flush=True)
        print(f"Group ID: {batch.group_id}", flush=True)
        print(f"Records prefix: {batch.records_prefix}", flush=True)
        for ev in batch.evaluations:
            print(
                f"  eval={ev.identity.eval_ref.name}  run_id={ev.identity.run_id}  out={ev.identity.output_dir}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
