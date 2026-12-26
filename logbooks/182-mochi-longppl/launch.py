# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit one bounded Mochi evaluation from the checked-out research revision."""

import argparse
import subprocess
from dataclasses import replace
from pathlib import Path

from fray.iris_backend import convert_constraints, convert_resources, resolve_coscheduling, wrap_multiprocess
from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint, EnvironmentSpec
from iris.rpc import job_pb2
from marin.training.levanter import resolve_training_env
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from experiments.grug.moe_hero_ep.ops.vibe_check.config import sampling_resources

PREFIX = "s3://marin-us-east-02a/marin"
PANELS = {"b": "crossbooks262-3158ebe1", "c": "project262-43940ef8"}
ISSUE = "https://github.com/marin-community/marin-logbooks/issues/182"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=[32, 64], required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    git = ["git", "rev-parse", "HEAD"]
    revision = subprocess.check_output(git, text=True).strip()
    job = f"lp182-mochi-{args.attempt}"
    command = ["python", "-m", "logbooks.182-mochi-longppl.hero", "--smoke-first", "--context-shards", "4"]
    for label, corpus in PANELS.items():
        command.extend(["--corpus", f"{PREFIX}/experiments/cg169/corpus/{corpus}.jsonl.gz"])
        command.extend(["--out", f"{PREFIX}/experiments/lp182/scores/{job}-{label}.jsonl"])

    config = replace(sampling_resources(), replicas=args.gpus // 4, target_cluster="cw-us-east-08a")
    resources = convert_resources(config)
    entrypoint = wrap_multiprocess(Entrypoint(command=command), resources, 4)
    env = resolve_training_env(
        base_env={
            "JAX_PLATFORMS": "cuda",
            "JAX_ENABLE_PGLE": "false",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.75",
            "XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async",
            "WANDB_MODE": "disabled",
            "GIT_COMMIT": revision,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "MARIN_PREFIX": PREFIX,
        },
        resources=config,
    )
    environment = EnvironmentSpec(env_vars=env, extras=["gpu"], secret_behavior=SecretBehavior.ISOLATE)
    gang = resolve_coscheduling(config, config.replicas)
    constraints = convert_constraints(config)
    print(job, revision, config.replicas, resources, gang, command, flush=True)
    if not args.submit:
        return
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("Use a clean snapshot of the published branch")
    with connect_controller(cluster_name="marin", config_file=None, controller_url=None) as endpoint:
        with IrisClient.remote(
            endpoint.url, credentials=endpoint.credentials, workspace=Path.cwd(), timeout_ms=120000
        ) as client:
            submitted = client.submit(
                entrypoint,
                name=job,
                resources=resources,
                replicas=config.replicas,
                environment=environment,
                constraints=constraints,
                coscheduling=gang,
                ports=["jax"],
                scheduling_timeout=Duration.from_hours(8),
                timeout=Duration.from_hours(3),
                max_retries_failure=0,
                max_retries_preemption=1,
                existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
                tags=job_pb2.JobTags(category="evaluation", gh_issue=ISSUE),
                description="Score Mochi with three history lengths for LongPPL",
            )
            print(submitted.job_id)


if __name__ == "__main__":
    main()
