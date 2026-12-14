# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one EP8 or EP16 gang at a time. No trainer, Ray, or RL weight installation."""

import argparse
import hashlib
import json
from pathlib import Path

from iris.client.client import iris_ctx
from iris.cluster.setup_scripts import default_setup_script
from iris.cluster.types import CoschedulingConfig, Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration

from vendor.skyrl.cloud.iris.runtime_environment import IRIS_TASK_IMAGE
from vendor.skyrl.marinskyrl.model_manifest import MODEL_MANIFEST_FILENAME, ModelManifest

from .decode_plan import ARMS

HERE = Path(__file__).resolve().parent


def submit(arm, args):
    run = args.run
    path = StoragePath(f"{args.output}/{arm}-{run}.json")
    assert not path.exists()
    if arm != "tp1":
        assert StoragePath(args.output + "/baseline.json").exists()
    setup = """set -euo pipefail
cd "$IRIS_WORKDIR"
skyrl="$PWD/vendor/skyrl"
bash "$skyrl/cloud/iris/bootstrap_runtime.sh" "$skyrl" "$PWD/.decode-env" "$PWD/.decode-env/runtime" megatron production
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
        name=f"decode-{arm}-{run}",
        task_image=IRIS_TASK_IMAGE,
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        entrypoint=Entrypoint.from_command(
            "python",
            "-m",
            "logbooks.140-mochi-levanter.decode_worker",
            arm,
            run,
            args.output,
            args.fingerprint,
            args.model,
            args.draft,
        ),
        resources=ResourceSpec(cpu=116, memory="880GB", disk="1TB", device=gpu_device("GB200", 4)),
        environment=env,
        replicas=ARMS[arm].hosts,
        coscheduling=CoschedulingConfig(group_by="nvlink.domain", group_sizes=(ARMS[arm].hosts,)),
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        scheduling_timeout=Duration.from_seconds(3600),
        timeout=Duration.from_seconds(2400),
    )
    print("GPU_JOB", job.job_id, flush=True)
    job.wait(timeout=6200, raise_on_failure=True)
    report = json.loads(path.read_bytes())
    assert report["panel"] == args.fingerprint and report["arm"] == arm
    print("MEASURED", arm, report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Unique run suffix")
    parser.add_argument("output", help="Storage directory containing panel.json")
    parser.add_argument("fingerprint", help="Expected SHA-256 of panel.json")
    parser.add_argument("model")
    parser.add_argument("draft")
    parser.add_argument("arms", nargs="+", choices=tuple(ARMS))
    args = parser.parse_args()
    panel = StoragePath(args.output + "/panel.json").read_bytes()
    assert hashlib.sha256(panel).hexdigest() == args.fingerprint
    print("PANEL", args.fingerprint, sum(sum(g["lengths"]) for g in json.loads(panel)), flush=True)
    if any(ARMS[arm].proposals for arm in args.arms):
        marker = args.draft + "/" + MODEL_MANIFEST_FILENAME
        draft = ModelManifest.from_mapping(json.loads(StoragePath(marker).read_bytes()), marker)
        if draft.identity != "sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468":
            raise ValueError("Expected the original two-layer interleaved Mochi draft")
        print("DRAFT_IDENTITY", draft.identity, flush=True)
    if any(arm.startswith("tp2") for arm in args.arms):
        digest = hashlib.sha256((HERE / "tp2_overlay/grugmoe.py").read_bytes()).hexdigest()
        assert digest == "c7d544db1f1710f5f8ba188c5a1267f506f39aa0fd3f1a45122ae5a284777a73"
    for arm in args.arms:
        submit(arm, args)
