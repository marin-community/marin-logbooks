# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch one sequential EP16 allocation for frozen-checkpoint validation."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from iris.client.client import iris_ctx
from iris.cluster.setup_scripts import default_setup_script
from iris.cluster.types import CoschedulingConfig, Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from vendor.skyrl.cloud.iris.runtime_environment import IRIS_TASK_IMAGE
from vendor.skyrl.marinskyrl.model_manifest import MODEL_MANIFEST_FILENAME, ModelManifest

from .decode_plan import ARMS
from .decode_worker import FINGERPRINT
from .val_checks import prompts


def submit(run, output, model, draft):
    plan = ARMS["tp1ds4"]
    prefix = f"validate-{run}"
    path = StoragePath(f"{output}/{prefix}.json")
    hosts = [StoragePath(f"{output}/{prefix}-widths-{i}.json") for i in range(plan.hosts)]
    for key in (path, *hosts):
        if key.exists():
            raise FileExistsError(prefix)
    setup = """set -euo pipefail
cd "$IRIS_WORKDIR"
runtime="$PWD/.decode-env"
bash vendor/skyrl/cloud/iris/bootstrap_runtime.sh "$PWD/vendor/skyrl" "$runtime" "$runtime/runtime" megatron production
"""
    env = EnvironmentSpec(
        setup_scripts=[default_setup_script(extras=["cpu"]), setup],
        env_vars={
            "NCCL_NET": "IB",
            "NCCL_SOCKET_FAMILY": "AF_INET",
            "NCCL_IB_HCA": "ibp",
            "NCCL_IB_DISABLE": "0",
            "OMP_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        },
    )
    job = iris_ctx().client.submit(
        name=f"decode-validation-{run}",
        task_image=IRIS_TASK_IMAGE,
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        entrypoint=Entrypoint.from_command(
            "bash",
            "-c",
            'export PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:${PYTHONPATH:-}"; exec python -m "$@"',
            "validation",
            f"{__package__}.decode_worker",
            run,
            output,
            model,
            draft,
        ),
        resources=ResourceSpec(cpu=116, memory="880GB", disk="1TB", device=gpu_device("GB200", 4)),
        environment=env,
        replicas=plan.hosts,
        coscheduling=CoschedulingConfig(group_by="nvlink.domain", group_sizes=(plan.hosts,)),
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        scheduling_timeout=Duration.from_seconds(3600),
        timeout=Duration.from_seconds(2800),
    )
    print("GPU_JOB", job.job_id, flush=True)
    job.wait(timeout=6500, raise_on_failure=True)
    report = json.loads(path.read_bytes())
    if report["panel"] != FINGERPRINT:
        raise ValueError("Unexpected panel")
    print("VALIDATION", json.dumps(report), flush=True)
    if report["findings"]:
        raise RuntimeError("Inspect the aggregate report for failed screening gates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("output")
    parser.add_argument("model")
    parser.add_argument("draft")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{2}", args.run):
        raise ValueError("Expected two-digit run ordinal")
    panel = StoragePath(args.output + "/panel.json").read_bytes()
    if hashlib.sha256(panel).hexdigest() != FINGERPRINT:
        raise ValueError("Unexpected panel")
    prompts(json.loads(panel))
    if digest(json.loads(StoragePath(args.model + "/export-request.json").read_bytes())) != MOCHI_EXPORT_ID:
        raise ValueError("Unexpected Mochi export identity")
    print("FROZEN", FINGERPRINT, MOCHI_EXPORT_ID, flush=True)
    marker = args.draft + "/" + MODEL_MANIFEST_FILENAME
    draft = ModelManifest.from_mapping(json.loads(StoragePath(marker).read_bytes()), marker)
    if draft.identity != "sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468":
        raise ValueError("Unexpected draft identity")
    for source in sorted(Path(__file__).resolve().parent.glob("*.py")):
        print("SOURCE", source.name, hashlib.sha256(source.read_bytes()).hexdigest(), flush=True)
    submit(args.run, args.output, args.model, args.draft)
