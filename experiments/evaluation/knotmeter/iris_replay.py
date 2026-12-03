# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit one colocated Snowball AgentX replay arm in the input storage region."""

import argparse
import dataclasses
from pathlib import Path

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.constraints import region_constraint
from iris.cluster.types import Entrypoint, ResourceSpec, tpu_device
from marin.inference.config import SNOWBALL_AGENTX_PROFILES
from rigging.timing import Duration

from experiments.evaluation.knotmeter.iris_environment import agentx_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--profile", choices=tuple(SNOWBALL_AGENTX_PROFILES), required=True)
    parser.add_argument("--backend", choices=("native", "compiled"), required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--workload", required=True, help="Region-local FineStore manifest or remote JSON receipt")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--capture-routes", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    geometry = SNOWBALL_AGENTX_PROFILES[args.profile]
    if args.capture_routes and args.backend != "native":
        parser.error("route capture requires the native backend")

    if args.backend == "native":
        module = "native_snowball_probe"
        backend_args = ["--profile", args.profile]
        if args.capture_routes:
            backend_args.append("--capture-routes")
        env = {"JAX_PLATFORMS": "tpu", "LIBTPU_INIT_ARGS": geometry.libtpu_init_args}
    else:
        module = "tpu_probe"
        backend_args = ["--chips", str(geometry.expert_shards)]
        env = {"JAX_PLATFORMS": "tpu,cpu", "NEW_MODEL_DESIGN": "1"}
    environment = dataclasses.replace(agentx_environment(extras=("tpu",)), env_vars=env)
    entrypoint = Entrypoint.from_command(
        "python",
        "-u",
        "-m",
        f"experiments.evaluation.knotmeter.{module}",
        "--weights",
        args.weights,
        "--workload",
        args.workload,
        "--concurrency",
        str(args.concurrency),
        *backend_args,
    )
    with connect_controller(cluster_name="marin") as endpoint:
        client = IrisClient.remote(endpoint.url, workspace=Path.cwd(), credentials=endpoint.credentials)
        job = client.submit(
            entrypoint=entrypoint,
            name=args.name,
            resources=ResourceSpec(cpu=16, memory="96GB", disk="90GB", device=tpu_device(geometry.tpu_type)),
            environment=environment,
            constraints=[region_constraint([args.region])],
            timeout=Duration.from_seconds(args.timeout),
        )
    print(job.job_id)


if __name__ == "__main__":
    main()
