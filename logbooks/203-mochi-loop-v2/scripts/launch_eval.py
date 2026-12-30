# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluation launcher for mochi-loop-v2 (#203) using Marin's production curated eval stack.

Strictly enforces:
- Root Iris job name prefix `loopv2-` (so all jobs live under `/benfeuer/loopv2-*`)
- `cw-us-east-08a` at `BATCH` priority with no artificial job timeout
- Production Mochi SFT2 BF16 serving geometry (TP1/DP16/EP16, FULL_AND_PIECEWISE CUDA graphs)
- Isolated secrets (no ambient plaintext credential forwarding)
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

DEFAULT_MODEL_YAML = Path(__file__).resolve().parent.parent / "configs" / "Mochi-SFT2-step404731.yaml"
DEFAULT_EVAL_YAML = Path("experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml")
DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1"
DEFAULT_ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/203"


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch mochi-loop-v2 evaluation under /benfeuer/loopv2-.")
    parser.add_argument("--arm-name", required=True, help="Short arm slug, e.g. armE-global-stack")
    parser.add_argument("--checkpoint-s3", required=True, help="S3 URI of BF16 schema-3 HF checkpoint to serve")
    parser.add_argument(
        "--evals",
        default="genomeqa,arc-agi-2,ifbench,gpqa-diamond,livecodebench",
        help="Comma-separated benchmark names",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on items per benchmark (default None: uses full set or stratified source_rows in eval-yaml; avoid head-of-file limit on CohortOrder.SOURCE benchmarks!)",
    )
    parser.add_argument(
        "--allow-head-limit",
        action="store_true",
        help="Explicitly acknowledge head-of-file truncation when passing --limit.",
    )
    parser.add_argument("--seed", default="0", help="Deterministic request seed, or 'none' for policy default")
    parser.add_argument("--run-tag", default=None, help="Optional run tag suffix (e.g. s1 for seed 1)")
    parser.add_argument("--job-name", default=None, help="Optional explicit Iris job name (must start with loopv2-)")
    parser.add_argument("--served-model-name", default=None, help="Optional explicit served model name (for exact hook .npz lookup)")
    parser.add_argument("--model-identity", default=None, help="Optional explicit model provenance identity (e.g. HF repo@rev)")
    parser.add_argument("--priority", choices=("batch", "interactive"), default="batch", help="Iris priority band")
    parser.add_argument("--version", default="mochi-loop-v2", help="Evaluation cohort version label (e.g. marin-2026-12-10)")
    parser.add_argument("--max-infra-failure-fraction", type=float, default=None, help="Per-eval infra_error fraction cap (e.g. 0.02 for marin-2026-12-10)")
    parser.add_argument("--max-concurrent", type=int, default=5, help="Concurrent evals sharing the 16xGB200 server")
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--model-yaml", type=Path, default=DEFAULT_MODEL_YAML)
    parser.add_argument("--eval-yaml", type=Path, default=DEFAULT_EVAL_YAML)
    parser.add_argument("--secret-ref", action="append", default=[], help="Optional OpenBao secret refs")
    parser.add_argument("--description", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and not args.allow_head_limit:
        raise SystemExit(
            "Refusing silent head-of-file --limit truncation (CohortOrder.SOURCE bias). "
            "Use a stratified/full --eval-yaml (with run.source_rows and --limit omitted), "
            "or pass --allow-head-limit explicitly."
        )

    base_model = load_model_config(args.model_yaml)
    arm_slug = f"{args.arm_name}-{args.run_tag}" if args.run_tag else args.arm_name
    served_name = args.served_model_name or f"mochi-sft2-{arm_slug}"
    arm_model = replace(
        base_model,
        name=served_name,
        location=args.checkpoint_s3.rstrip("/"),
        identity=args.model_identity or base_model.identity,
    )

    configured = load_evaluations(args.eval_yaml)
    wanted = [x.strip() for x in args.evals.split(",") if x.strip()]
    by_name = {entry.name: entry for entry in configured}
    missing = [w for w in wanted if w not in by_name]
    if missing:
        raise SystemExit(f"Unknown evaluations in {args.eval_yaml}: {missing}")
    selected_evals = tuple(by_name[w] for w in wanted)

    seed_val = None if str(args.seed).lower() == "none" else int(args.seed)
    default_seed_val = None if seed_val is None else 0
    max_infra = (
        {w: args.max_infra_failure_fraction for w in wanted}
        if args.max_infra_failure_fraction is not None
        else {}
    )

    priority_band = (
        job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    )
    desc = args.description or f"mochi-loop-v2 {arm_slug} ({args.evals}, limit={args.limit}, seed={seed_val})"
    spec = LaunchSpec(
        model=arm_model,
        evals=selected_evals,
        platform=Platform.GPU,
        accelerator=None,
        limit=args.limit,
        max_concurrent=args.max_concurrent,
        instances=1,
        seed=seed_val,
        default_seed=default_seed_val,
        records_prefix=args.records_prefix,
        submission_cluster=EVALUATION_CONTROLLER_CLUSTER,
        federated_cluster="cw-us-east-08a",
        priority_band=priority_band,
        version=args.version,
        description=desc,
        tags=JobTags(category="evaluation", gh_issue=DEFAULT_ISSUE_URL),
        run_ids={w: f"loopv2-{arm_slug}-{w}" for w in wanted},
        secret_refs=tuple(args.secret_ref),
        max_infra_failure_fractions=max_infra,
    )

    batch = build_evaluation_batch(spec, _launch_provenance(), _launch_user())
    _print_plan(spec, batch)
    if args.dry_run:
        return 0

    job_name = args.job_name or f"loopv2-eval-{arm_slug}"
    if not job_name.startswith("loopv2-"):
        raise SystemExit(f"--job-name must start with 'loopv2-', got {job_name!r}")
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
            priority_band=priority_band,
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
