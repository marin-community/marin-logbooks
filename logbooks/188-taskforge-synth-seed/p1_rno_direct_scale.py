# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Wait for smoke-checked RNO registrations before admitting the new pilot workpieces."""

import argparse
import time

from iris.client.client import iris_ctx
from p0_driver import RNO_MODELS, RNO_ROUTES
from p1_direct_materialization import publish_acceptances, run_materialization
from rigging.filesystem.storage_path import StoragePath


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
    parser.add_argument("--checked-private-brokers", nargs=2)
    parser.add_argument("--private-slots", type=int)
    args = parser.parse_args()
    client = iris_ctx().client
    expected = (args.deepseek_root + "/0", args.mistral_root + "/0")
    print("P1_RNO_WAIT", args.family, args.slots, flush=True)
    routes = RNO_ROUTES
    slots = args.slots
    if args.checked_private_brokers and (args.private_slots is None or not 0 < args.private_slots <= args.slots):
        parser.error("Checked private brokers require a permit cap within the full allocation")
    options = [RNO_ROUTES]
    if args.checked_private_brokers:
        options.append(tuple(args.checked_private_brokers))
    while True:
        candidate = next(
            (pair for pair in options if all(
                any(entry.task_id == task and entry.metadata.get("model") == model
                    for entry in client.list_endpoint_instances(route))
                for route, task, model in zip(pair, expected, RNO_MODELS, strict=True)
            )),
            None,
        )
        if candidate and args.canary.exists():
            routes = candidate
            slots = args.slots if candidate == RNO_ROUTES else args.private_slots
            break
        time.sleep(15)
    print("P1_RNO_READY", args.family, slots, "stable" if routes == RNO_ROUTES else "private", flush=True)
    pilot = args.root / "p1/fresh-v11"
    output = pilot / "direct-materialization" / args.family / "scale-rno-v1"
    run_materialization(
        args.root, output, args.runtime, args.family,
        canary_receipt=args.canary, spare_slots=slots, teacher_routes=routes,
        daytona_api_key_env="DAYTONA_RL_API_KEY" if args.daytona_rl else None,
        canary_runtime=args.canary_runtime,
        teacher_tasks=expected,
    )
    print("P1_DIRECT_PUBLISHED", args.family,
          publish_acceptances(pilot, output / "receipt.json", args.runtime), flush=True)


if __name__ == "__main__":
    main()
