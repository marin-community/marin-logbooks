# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan or submit the coordinator-registered scoring-only Iris diagnostic."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from cloud.iris.iris_backend import _gpu_constraints, _gpu_multinode, _gpu_resources
from cloud.iris.ray_ports import RayPort
from cloud.iris.runtime_environment import RuntimeProfile, task_setup_command
from cloud.iris.submission import submission_client
from huggingface_hub import get_token
from iris.cluster.types import Entrypoint, EnvironmentSpec
from iris.rpc import job_pb2
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import SecretBehavior
from rigging.timing import Duration

from experiments.post_training.structure_closure.numerics_diag import (
    GPUS_PER_TASK,
    MAX_OUTPUT_BYTES,
    MODULE,
    NUM_TASKS,
    TIMEOUT_SECONDS,
)
from experiments.post_training.structure_closure.router_rounding_diag import MODULE as ROUNDING_MODULE

MODULES = {
    "v1": MODULE,
    "v2": ROUNDING_MODULE,
    "v3": "experiments.post_training.structure_closure.serving_replay_diag",
    "v4": "experiments.post_training.structure_closure.serving_replay_diag",
    "v5": "experiments.post_training.structure_closure.serving_replay_diag",
    "config-v1": "experiments.post_training.structure_closure.serving_engine_config_probe",
}
IMAGE = "ghcr.io/marin-community/iris-task@sha256:867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-directory", type=Path, required=True)
    parser.add_argument("--priority", choices=["interactive"], required=True)
    parser.add_argument("--attempt", choices=tuple(MODULES), required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    preflight = args.attempt == "config-v1"
    job = (
        "/benfeuer/mochi-sc-vllm-config-20261202-v1"
        if preflight
        else f"/benfeuer/mochi-sc-numerics-diag-20261202-{args.attempt}"
    )
    output = (
        "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/"
        f"numerics-diag-20261202-{args.attempt}"
    )
    if preflight:
        output = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/numerics-diag-vllm-config-20261202-v1"
    module = MODULES[args.attempt]
    num_tasks = 1 if preflight else (4 if args.attempt in ("v3", "v4", "v5") else NUM_TASKS)
    gpus_per_task = 1 if preflight else GPUS_PER_TASK
    timeout_seconds = 1800 if preflight else TIMEOUT_SECONDS
    output_limit = 64 * 2**20 if preflight else MAX_OUTPUT_BYTES
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Publish and clean the diagnostic source before planning/submission")
    command = [
        "bash",
        "-lc",
        "\n".join(
            [
                "set -euo pipefail",
                "source /app/vendor/skyrl/cloud/iris/load_runtime_environment.sh",
                'load_runtime_environment "$(skyrl_task_runtime_file)"',
                "cd /app",
                'exec "$IRIS_VENV/bin/python" ' + shlex.join(["-m", module, "--output-prefix", output]),
            ]
        ),
    ]
    plan = {
        "root": job,
        "source": source,
        "output": output,
        "image": IMAGE,
        "replicas": num_tasks,
        "gpus_per_task": gpus_per_task,
        "priority": args.priority,
        "timeout_seconds": timeout_seconds,
        "output_limit_bytes": output_limit,
        "command": command,
        "new_generations": 0,
        "optimizer_updates": 0,
        "storage_admission": "Coordinator accepted11:58UTC109.2TiB/21.8% for16GiB; fresh collector not required",
    }
    if args.attempt == "v5":
        preflight_uri = (
            "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/"
            "numerics-diag-vllm-config-20261202-v1/receipt.json"
        )
        filesystem, key = filesystem_for(preflight_uri)
        with filesystem.open(key, "rb") as stream:
            content = stream.read(65537)
        evidence = json.loads(content)
        if len(content) > 65536 or not evidence["passed"] or not evidence["fixed_config"]["dispatcher_constructed"]:
            raise RuntimeError("Registered native engine-config preflight has not passed")
        subprocess.run(
            [
                "git",
                "diff",
                "--exit-code",
                evidence["source"],
                "--",
                "experiments/post_training/structure_closure/serving_replay_diag.py",
            ],
            check=True,
            capture_output=True,
        )
        plan["native_engine_preflight"] = {"uri": preflight_uri, "sha256": hashlib.sha256(content).hexdigest()}
    state = args.state_directory
    if not args.submit:
        (state / f"numerics-diag-{args.attempt}-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan))
        return
    if json.loads((state / f"numerics-diag-{args.attempt}-plan.json").read_text()) != plan:
        raise RuntimeError("Exact source and plan must match the checked plan")
    attempt = state / f"numerics-diag-{args.attempt}-attempt.json"
    if attempt.exists():
        raise RuntimeError("Submission already attempted: reconcile the exact job before any retry")
    secret_values = {name: os.environ[name] for name in ("CW_KEY_ID", "CW_KEY_SECRET")}
    secret_values["HF_TOKEN"] = get_token()
    if not secret_values["HF_TOKEN"]:
        raise RuntimeError("Pinned tokenizer read credential is unavailable")
    env = {
        "GIT_COMMIT": source,
        "OMP_NUM_THREADS": "2",
        "OT_AGENT_RAY_OBJECT_STORE_CAP_GIB": "8",
        "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
        "PYTHONPATH": "/app:/app/vendor/skyrl:/app/vendor/skyrl/skyrl-train:/app/vendor/skyrl/skyrl-gym",
    }
    if args.attempt in ("v3", "v4", "v5", "config-v1"):
        env["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    resources = _gpu_resources(
        "GB200",
        gpus_per_task,
        cpu=8 if preflight else 120,
        memory="64GiB" if preflight else "813GiB",
        disk="64GiB" if preflight else "2TiB",
    )
    constraints = _gpu_constraints(resources.to_proto(), replicas=num_tasks)
    receipt = {**plan, "attempt_utc": datetime.now(UTC).isoformat()}
    with submission_client(str(Path.home() / ".config/marin/clusters/cw-us-east-08a.yaml"), None, None, Path.cwd()) as (
        client,
        pin,
    ):
        if pin is not None:
            raise RuntimeError("Unexpected runtime source pin")
        attempt.write_text(json.dumps(receipt, indent=2) + "\n")
        handle = client.submit(
            entrypoint=Entrypoint.from_command(*command),
            name=job.rsplit("/", 1)[-1],
            task_image=IMAGE,
            container_profile="CONTAINER_PROFILE_DEFAULT",
            resources=resources,
            environment=EnvironmentSpec(
                env_vars=env,
                secrets=secret_values,
                secret_behavior=SecretBehavior.ISOLATE,
                extras=["gpu"],
                setup_scripts=[task_setup_command(RuntimeProfile.MEGATRON)],
            ),
            constraints=constraints or None,
            coscheduling=_gpu_multinode("GB200", gpus_per_task, num_tasks),
            replicas=num_tasks,
            ports=[port.value for port in RayPort],
            max_retries_failure=0,
            max_retries_preemption=0,
            max_task_failures=0,
            priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
            timeout=Duration.from_seconds(timeout_seconds),
        )
        if str(handle.job_id) != job:
            raise RuntimeError(f"Returned job identity differs from registration: {handle.job_id}")
        receipt["accepted_utc"] = datetime.now(UTC).isoformat()
        (state / f"numerics-diag-{args.attempt}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"root": job, "source": source, "accepted_utc": receipt["accepted_utc"]}))


if __name__ == "__main__":
    main()
