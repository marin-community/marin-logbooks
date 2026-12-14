# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one four-node EP16 gang at a time. No trainer, Ray, or RL weight installation."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

from iris.client.client import iris_ctx
from iris.cluster.setup_scripts import default_setup_script
from iris.cluster.types import CoschedulingConfig, Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration

from vendor.skyrl.cloud.iris.runtime_environment import IRIS_TASK_IMAGE


def submit(arm, run, output, fingerprint, model):
    tp = int(arm[2])
    assert arm in ("tp1", "tp2") and re.fullmatch(r"[0-9]{2,6}", run)
    paths = [StoragePath(f"{output}/profile-{arm}-{run}-{i}.json") for i in range(4)]
    assert not any(p.exists() for p in paths)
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
        name=f"profile-{arm}-{run}",
        task_image=IRIS_TASK_IMAGE,
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        entrypoint=Entrypoint.from_command(
            "python", "-m", f"{__package__}.profile_worker", arm, run, output, fingerprint, model
        ),
        resources=ResourceSpec(cpu=116, memory="880GB", disk="1TB", device=gpu_device("GB200", 4)),
        environment=env,
        replicas=4,
        coscheduling=CoschedulingConfig(group_by="nvlink.domain", group_sizes=(4,)),
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        scheduling_timeout=Duration.from_seconds(3600),
        timeout=Duration.from_seconds(2400),
    )
    print("GPU_JOB", job.job_id, flush=True)
    job.wait(timeout=6200, raise_on_failure=True)
    reports = [json.loads(p.read_bytes()) for p in paths]
    assert all(r["panel"] == fingerprint and r["arm"] == arm and r["host"] == i for i, r in enumerate(reports))
    print("PROFILE", arm, json.dumps(summary(reports, tp)), flush=True)


def summary(reports, tp):
    workers = [r for h in reports for r in h["gpu"]]
    engines = [r for h in reports for r in h["cpu"]]
    assert len(workers) == 16 and sorted(r["ep"] for r in workers) == list(range(16))
    assert sorted((r["dp"], r["tp"]) for r in workers) == [(i, j) for i in range(16 // tp) for j in range(tp)]
    assert sorted(r["dp"] for r in engines) == list(range(16 // tp))
    assert all(r["tp_size"] == tp and r["steps"] == 6 and sum(r["graph_modes"].values()) == 6 for r in workers)
    assert all(r["schedule_us"] and r["update_us"] and r["interval_us"] for r in engines)
    families = sorted({k for r in workers for k in r["gpu_us"]})
    return {
        "rank_median_us_per_step": {k: median(r["gpu_us"].get(k, 0) / r["steps"] for r in workers) for k in families},
        "pooled_gpu_shares": {
            k: sum(r["gpu_us"].get(k, 0) for r in workers) / sum(r["wall_us"] for r in workers) for k in families
        },
        "worker_rank_median_us_per_step": median(r["wall_us"] / r["steps"] for r in workers),
        "unprofiled_worker_rank_median_us": median(r["unprofiled_interval_us"]["median"] for r in workers),
        "scheduler_rank_median_us": {
            k: median(r[k]["median"] for r in engines) for k in ["schedule_us", "update_us", "interval_us"]
        },
        "graph_modes": {
            k: sum(r["graph_modes"].get(k, 0) for r in workers)
            for k in sorted({k for r in workers for k in r["graph_modes"]})
        },
        "graph_replay_observed": sum(r["forwards_with_graph_launch"] for r in workers),
        "sampled_forwards": sum(r["steps"] for r in workers),
        "ranks_with_sampler_correlation": sum(r["sampler_correlations"] > 0 for r in workers),
        "active_requests_per_dp_range": [fn(n for r in workers for n in r["batch"]) for fn in (min, max)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("output")
    parser.add_argument("fingerprint")
    parser.add_argument("model")
    parser.add_argument("arm", choices=("tp1", "tp2"))
    args = parser.parse_args()
    panel = StoragePath(args.output + "/panel.json").read_bytes()
    if hashlib.sha256(panel).hexdigest() != args.fingerprint:
        raise ValueError("Panel changed")
    if args.arm == "tp2":
        overlay = Path(__file__).resolve().parent / "tp2_overlay/grugmoe.py"
        if (
            hashlib.sha256(overlay.read_bytes()).hexdigest()
            != "c7d544db1f1710f5f8ba188c5a1267f506f39aa0fd3f1a45122ae5a284777a73"
        ):
            raise ValueError("TP2 overlay changed")
    submit(args.arm, args.run, args.output, args.fingerprint, args.model)
