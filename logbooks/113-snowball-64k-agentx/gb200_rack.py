# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Coordinate one local server per GB200 tray inside a hard NVLink-domain gang."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

import httpx
from iris.actor.resolver import ResolvedEndpoint
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import JobInfo, get_job_info
from iris.cluster.platforms.k8s.coreweave_topology import (
    COSCHEDULE_NVLINK_DOMAIN,
    NVL72_GPUS_PER_NODE,
    gpu_gang_coscheduling_level,
)
from marin.inference.iris_vllm import (
    IrisGangCoordinator,
    iris_gang_coordinator,
    iris_vllm_followers,
    notify_iris_vllm_stopped,
    wait_for_iris_vllm_shutdown,
)
from rigging.timing import Duration, ExponentialBackoff


@dataclass(frozen=True)
class Rack:
    job: JobInfo
    fabric: str


def gb200_rack() -> Rack:
    """Require an Iris gang and check every local GPU's NVLink fabric health."""
    job = get_job_info()
    if job is None or job.num_tasks < 2 or job.advertise_host in ("127.0.0.1", "localhost"):
        raise RuntimeError("Rack mode requires a multi-tray Iris gang with routable addresses")
    if gpu_gang_coscheduling_level("GB200", NVL72_GPUS_PER_NODE, job.num_tasks) != COSCHEDULE_NVLINK_DOMAIN:
        raise ValueError("Rack mode requires hard single-domain placement")

    # Only rack launches install the SkyRL topology probe's optional dependencies.
    from cloud.iris.role_topology import FABRIC_LABEL, node_physical_labels, probe_fabric_info  # noqa: PLC0415

    labels = node_physical_labels(
        rank=job.task_index, gpus_per_node=NVL72_GPUS_PER_NODE, host=job.advertise_host, fabric_info=probe_fabric_info()
    )
    return Rack(job, labels[FABRIC_LABEL])


def rack_urls(endpoints: list[ResolvedEndpoint], trays: int, fabric: str) -> list[str]:
    """Reject duplicate or cross-domain endpoints and preserve Iris task order for both arms."""
    by_rank = sorted(endpoints, key=lambda endpoint: int(endpoint.metadata["rank"]))
    if [int(ep.metadata["rank"]) for ep in by_rank] != list(range(trays)):
        raise ValueError("Expected one endpoint for every GB200 task")
    if len({httpx.URL(ep.url).host for ep in by_rank}) != trays:
        raise ValueError("Each GB200 server must advertise a distinct address")
    if {ep.metadata["fabric"] for ep in by_rank} != {fabric}:
        raise ValueError("GB200 endpoints span multiple NVLink domains")
    return [ep.url for ep in by_rank]


@contextmanager
def rack_servers(rack: Rack, arm: str, server: AbstractContextManager[list[str]]) -> Iterator[list[str]]:
    """Yield every ready URL on task zero. Followers serve until the leader finishes the arm."""
    job = rack.job
    name = str(job.job_id).strip("/").replace("/", "-") + f"-agentx-{arm}"
    identity = IrisGangCoordinator(name, job.task_index, job.num_tasks)
    pool = name + "-workers"
    metadata = {"rank": str(job.task_index), "fabric": rack.fabric}
    with iris_gang_coordinator(identity, job.advertise_host, job.advertise_host):
        with server as local_urls:
            (url,) = local_urls
            with iris_ctx().registry.registered(pool, url, metadata):
                if job.task_index == 0:
                    with iris_vllm_followers(identity):
                        endpoints = []

                        def all_ready() -> bool:
                            nonlocal endpoints
                            endpoints = iris_ctx().resolver.resolve(pool).endpoints
                            return len(endpoints) >= job.num_tasks

                        ExponentialBackoff(initial=1.0, maximum=5.0).wait_until_or_raise(
                            all_ready, Duration.from_seconds(1800), "Timed out waiting for GB200 workers"
                        )
                        yield rack_urls(endpoints, job.num_tasks, rack.fabric)
                    return
                with httpx.Client(trust_env=False, timeout=30) as client:

                    def check_alive() -> None:
                        client.get(url + "/v1/models").raise_for_status()

                    wait_for_iris_vllm_shutdown(identity, check_alive)
        notify_iris_vllm_stopped(identity)
        yield []
