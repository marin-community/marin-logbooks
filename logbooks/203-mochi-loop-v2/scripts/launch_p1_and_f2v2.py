# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Submit combined P=1 collapse causal ablation + F2 v2 SFT2 activation extraction on 4x gb200-4x."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from uuid import uuid4

from iris.cli.connect import IRIS_CLUSTER_CONFIG_DIRS, open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp, device_variant_constraint
from iris.cluster.platforms.k8s.coreweave_topology import gpu_gang_coscheduling_level
from iris.cluster.types import CoschedulingConfig, Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from rigging.config_discovery import find_project_root, resolve_cluster_config

IRIS_TASK_IMAGE = (
    "ghcr.io/marin-community/iris-task@sha256:867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14"
)
DEFAULT_MODEL_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
DEFAULT_CORPUS_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v1"
DEFAULT_OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/round2_prep_v1"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-name", default="loopv2-p1-ablation-f2v2-extract")
    parser.add_argument("--model-source-uri", default=DEFAULT_MODEL_S3)
    parser.add_argument("--corpus-v1-prefix", default=DEFAULT_CORPUS_S3)
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_S3)
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    args = parser.parse_args()

    workspace = find_project_root(Path(__file__).resolve())
    assert workspace is not None
    cluster_cfg_path = resolve_cluster_config("marin", dirs=IRIS_CLUSTER_CONFIG_DIRS)
    rendezvous_uri = (
        f"s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/rendezvous/"
        f"{args.job_name}-{uuid4().hex[:8]}.txt"
    )
    setup_cmd = shlex.join(("bash", "/app/vendor/skyrl/cloud/iris/setup_task_runtime.sh", "megatron-export"))
    run_cmd = [
        "bash",
        "-lc",
        (
            "source /app/vendor/skyrl/cloud/iris/load_runtime_environment.sh && "
            "load_runtime_environment \"$(skyrl_task_runtime_file)\" && "
            + shlex.join(
                [
                    "python",
                    "/app/logbooks/203-mochi-loop-v2/scripts/p1_f2v2_node_entry.py",
                    "--model-source-uri",
                    args.model_source_uri,
                    "--corpus-v1-prefix",
                    args.corpus_v1_prefix,
                    "--out-prefix",
                    args.out_prefix,
                    "--rendezvous-uri",
                    rendezvous_uri,
                    "--gpus-per-node",
                    str(args.gpus_per_node),
                ]
            )
        ),
    ]

    resources = ResourceSpec(cpu=64, memory="700GB", disk="1TB")
    resources.device = gpu_device("GB200", args.gpus_per_node)
    coscheduling = CoschedulingConfig(
        group_by=gpu_gang_coscheduling_level("GB200", args.gpus_per_node, args.replicas)
    )
    constraints = [
        Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a"),
        device_variant_constraint(["gb200"]),
    ]

    with open_iris_client(
        config_file=cluster_cfg_path,
        workspace=workspace,
        extra_bundle_includes=("logbooks/203-mochi-loop-v2/**",),
    ) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_command(*run_cmd),
            name=args.job_name,
            task_image=IRIS_TASK_IMAGE,
            resources=resources,
            environment=EnvironmentSpec(
                env_vars={"PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                extras=["gpu"],
                setup_scripts=[setup_cmd],
            ),
            constraints=constraints,
            coscheduling=coscheduling,
            replicas=args.replicas,
            max_retries_failure=0,
            max_retries_preemption=4,
            priority_band=job_pb2.PRIORITY_BAND_BATCH,
            timeout=None,
            tags=job_pb2.JobTags(
                category="evaluation",
                gh_issue="https://github.com/marin-community/marin-logbooks/issues/203",
            ),
            description=(
                "Part A: 12-config causal ablation of Arm E P=1 collapse & safe-strong heads; "
                "Part B: extract SFT2 residuals on loop-corpus/v1 + Item 3 copy oracles for F2 v2 hysteresis probes"
            ),
        )
        print(f"JOB_ID={job.job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
