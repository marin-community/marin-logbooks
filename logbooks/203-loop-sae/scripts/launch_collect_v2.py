# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Submit a 16x GB200 Megatron gang job under /benfeuer/loopsae- on cw-us-east-08a (BATCH)."""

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--script", required=True, help="Path inside /app, e.g. /app/logbooks/203-loop-sae/scripts/collect_v2_activations.py")
    parser.add_argument("--model-source-uri", default=DEFAULT_MODEL_S3)
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--description", default="loop-sae 16x GB200 Megatron job")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    if not args.job_name.startswith("loopsae-"):
        raise ValueError(f"Job name must start with loopsae-, got {args.job_name!r}")

    workspace = find_project_root(Path(__file__).resolve())
    assert workspace is not None
    cluster_cfg_path = resolve_cluster_config("marin", dirs=IRIS_CLUSTER_CONFIG_DIRS)
    rendezvous_uri = (
        f"s3://marin-us-east-08a/marin/experiments/loop-sae/rendezvous/"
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
                    "/app/logbooks/203-loop-sae/scripts/node_entry_v2.py",
                    "--script",
                    args.script,
                    "--model-source-uri",
                    args.model_source_uri,
                    "--rendezvous-uri",
                    rendezvous_uri,
                    "--gpus-per-node",
                    str(args.gpus_per_node),
                    *extra,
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
        extra_bundle_includes=("logbooks/203-loop-sae/**", "logbooks/203-mochi-loop-v2/scripts/**"),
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
                category="development",
                gh_issue="https://github.com/marin-community/marin-logbooks/issues/203",
            ),
            description=args.description,
        )
        print(f"JOB_ID={job.job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
