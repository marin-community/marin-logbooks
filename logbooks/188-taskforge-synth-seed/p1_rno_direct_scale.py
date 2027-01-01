# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Wait for smoke-checked RNO registrations before admitting the new pilot workpieces."""

import argparse
import time

from iris.client.client import iris_ctx
from p1_direct_materialization import publish_acceptances, run_materialization
from rigging.filesystem.storage_path import StoragePath

ROUTES = ("/serve/teacher-deepseek-rno2a-188-scale", "/serve/teacher-mistral-rno2a-188-scale")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("family")
    parser.add_argument("canary", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("slots", type=int)
    parser.add_argument("deepseek_root")
    parser.add_argument("mistral_root")
    parser.add_argument("--daytona-rl", action="store_true")
    parser.add_argument("--canary-runtime")
    args = parser.parse_args()
    client = iris_ctx().client
    expected = (args.deepseek_root + "/0", args.mistral_root + "/0")
    print("P1_RNO_WAIT", args.family, args.slots, flush=True)
    while not all(
        any(entry.task_id == task for entry in client.list_endpoint_instances(route))
        for route, task in zip(ROUTES, expected, strict=True)
    ) or not args.canary.exists():
        time.sleep(15)
    print("P1_RNO_READY", args.family, args.slots, flush=True)
    pilot = args.root / "p1/fresh-v11"
    output = pilot / "direct-materialization" / args.family / "scale-rno-v1"
    run_materialization(
        args.root, output, args.runtime, args.family,
        canary_receipt=args.canary, spare_slots=args.slots, teacher_routes=ROUTES,
        daytona_api_key_env="DAYTONA_RL_API_KEY" if args.daytona_rl else None,
        canary_runtime=args.canary_runtime,
    )
    print("P1_DIRECT_PUBLISHED", args.family,
          publish_acceptances(pilot, output / "receipt.json", args.runtime), flush=True)


if __name__ == "__main__":
    main()
