# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a single TP1 DS4 observational probe or a TP1 capacity measurement."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from iris.client.client import iris_ctx
from iris.cluster.setup_scripts import default_setup_script
from iris.cluster.types import CoschedulingConfig, Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration

from vendor.skyrl.cloud.iris.runtime_environment import IRIS_TASK_IMAGE
from vendor.skyrl.marinskyrl.model_manifest import MODEL_MANIFEST_FILENAME, ModelManifest

from .capacity_plan import ARMS as CAPACITY_ARMS
from .capacity_plan import MEASUREMENT_BUDGET, WINDOWS
from .decode_plan import ARMS
from .decode_worker import save
from .tree_reduce import summarize

HERE = Path(__file__).resolve().parent


def model_paths(arm, model, draft):
    if arm not in CAPACITY_ARMS:
        raise ValueError("Expected TP1 or DS2")
    return (model, draft) if ARMS[arm].proposals else (model,)


def submit(args):
    run = args.run
    arm = args.arm
    tree = args.diagnostic == "tree"
    prefix = f"{args.diagnostic}-{arm}-{run}"
    path = StoragePath(f"{args.output}/{prefix}.json")
    panel = StoragePath(f"{args.output}/{prefix}-panel.json")
    hosts = [StoragePath(f"{args.output}/{prefix}-host-{i}.json") for i in range(ARMS[arm].hosts)]
    failed = StoragePath(f"{args.output}/{prefix}-failed.json")
    for key in (path, panel, *hosts, failed):
        if key.exists():
            raise FileExistsError(prefix)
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
        name=prefix,
        task_image=IRIS_TASK_IMAGE,
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        entrypoint=Entrypoint.from_command(
            "python",
            "-m",
            "logbooks.140-mochi-levanter.diagnostic_worker",
            arm,
            run,
            args.output,
            args.fingerprint,
            args.model,
            args.draft,
            args.window,
            str(args.deadline),
        ),
        resources=ResourceSpec(cpu=116, memory="880GB", disk="1TB", device=gpu_device("GB200", 4)),
        environment=env,
        replicas=ARMS[arm].hosts,
        coscheduling=CoschedulingConfig(group_by="nvlink.domain", group_sizes=(ARMS[arm].hosts,)),
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        scheduling_timeout=Duration.from_seconds(3600 if tree else 300),
        timeout=Duration.from_seconds(2400 if tree else 1575),
    )
    print("GPU_JOB", job.job_id, flush=True)
    job.wait(timeout=6200 if tree else 1585, raise_on_failure=True)
    report = json.loads((panel if args.diagnostic == "tree" else path).read_bytes())
    assert report["panel"] == args.fingerprint and report["arm"] == arm
    if args.diagnostic == "tree":
        probe = summarize([json.loads(key.read_bytes()) for key in hosts])
        expected = report["counters"]["vllm:spec_decode_num_drafts_total"] / probe["stride"]
        if not (0.85 * expected < probe["rounds"] < 1.15 * expected):
            raise ValueError("Unexpected verifier sample coverage")
        probe["instrumented_seconds"] = report["summary"]["makespan"]
        report["probe"] = probe
        save(args.output, prefix, report)
        print("TREE", json.dumps({k: v for k, v in probe.items() if k != "by_local_decode_and_scheduled"}), flush=True)
    elif report["window"] != args.window:
        raise ValueError("Unexpected capacity window")
    print("MEASURED", arm, report["summary"], flush=True)


if __name__ == "__main__":
    deadline = time.time() + MEASUREMENT_BUDGET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Unique run suffix")
    parser.add_argument("output", help="Storage directory containing panel.json")
    parser.add_argument("fingerprint", help="Expected SHA-256 of panel.json")
    parser.add_argument("model")
    parser.add_argument("draft")
    parser.add_argument("diagnostic", choices=("tree", "capacity"))
    parser.add_argument("--arm", choices=CAPACITY_ARMS)
    parser.add_argument("--window", choices=WINDOWS)
    args = parser.parse_args()
    if args.diagnostic == "capacity":
        if not args.arm or not args.window:
            parser.error("Capacity requires --arm and --window")
        if len(args.run) != 2 or not args.run.isdigit():
            parser.error("Use a fresh two-digit capacity run ID")
    else:
        if args.arm or args.window:
            parser.error("Only capacity accepts --arm and --window")
        args.arm = "tp1ds4"
        args.window = "tree"
    args.deadline = deadline
    if ARMS[args.arm].proposals and not args.draft:
        parser.error("This diagnostic requires a draft")
    if not ARMS[args.arm].proposals and args.draft:
        parser.error("Plain TP1 uses an empty draft argument")
    panel = StoragePath(args.output + "/panel.json").read_bytes()
    assert hashlib.sha256(panel).hexdigest() == args.fingerprint
    print("PANEL", args.fingerprint, sum(sum(g["lengths"]) for g in json.loads(panel)), flush=True)
    if ARMS[args.arm].proposals:
        marker = args.draft + "/" + MODEL_MANIFEST_FILENAME
        draft = ModelManifest.from_mapping(json.loads(StoragePath(marker).read_bytes()), marker)
        if draft.identity != "sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468":
            raise ValueError("Expected the original two-layer interleaved Mochi draft")
        print("DRAFT_IDENTITY", draft.identity, flush=True)
    if args.diagnostic == "capacity":
        for model in model_paths(args.arm, args.model, args.draft):
            json.loads(StoragePath(model + "/config.json").read_bytes())
    for source in sorted(HERE.glob("*.py")):
        print("SOURCE", source.name, hashlib.sha256(source.read_bytes()).hexdigest(), flush=True)
    submit(args)
