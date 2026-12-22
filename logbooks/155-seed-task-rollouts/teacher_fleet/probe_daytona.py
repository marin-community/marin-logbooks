# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Create and delete one Daytona sandbox in one account, reporting success or failure only.

Answers one question: can a job on this cluster reach the Daytona API and create a sandbox in the requested
account? It prints a single verdict line per account and nothing else. It never prints the API key, the
environment, or an exception message: a provider error can echo request context, and these lines land in
job logs.

Run it as a small CPU job with the account's secret and the SDK extra::

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --cpu 1 --memory 8g --disk 10g \\
        --enable-extra-resources --secret-behavior isolate --secret-ref secret/tasks/users/me/daytona \\
        --extra shellbox:daytona --egress-allow app.daytona.io:443 --egress-allow '*.app.daytona.io:443' \\
        -- python -c "$(cat probe_daytona.py)" --account data
"""

import argparse
import sys

import time
import uuid

from daytona import (
    CreateSandboxFromImageParams,
    CreateSandboxFromSnapshotParams,
    CreateSnapshotParams,
    Daytona,
    DaytonaConfig,
    Image,
    Resources,
)
from rigging.secrets import get_secret

API_URL = "https://app.daytona.io/api"
TARGET = "us"
# The RL entry may store its key under the account-specific name or the generic one the RL launchers use;
# report which name matched, never the value.
KEY_ENV = {
    "data": ("DAYTONA_DATA_API_KEY",),
    "rl": ("DAYTONA_RL_API_KEY", "DAYTONA_API_KEY"),
    "eval": ("DAYTONA_EVAL_API_KEY",),
}
CREATE_TIMEOUT_SECONDS = 300
DELETE_TIMEOUT_SECONDS = 180
PROBE_DOCKERFILE = "FROM debian:bookworm-slim\nRUN echo sandbox-probe > /probe.txt\n"
PROBE_REGISTRY_IMAGE = "debian:bookworm-slim"
SNAPSHOT_POLL_SECONDS = 5
SNAPSHOT_BUILD_TIMEOUT_SECONDS = 900
PROBE_CPUS = 1
PROBE_MEMORY_GB = 2
PROBE_DISK_GB = 5


def _error_kind(error: BaseException) -> str:
    """Name the failure without its message, which may quote request context."""
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    return f"{type(error).__name__}" + (f"(status={status})" if status else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", default="data", choices=tuple(KEY_ENV))
    parser.add_argument(
        "--image",
        default="stock",
        choices=("stock", "dockerfile", "registry", "snapshot"),
        help="stock Debian image, a declared Dockerfile the provider builds, or a plain registry reference",
    )
    args = parser.parse_args()

    api_key = None
    key_name = ""
    for candidate in KEY_ENV[args.account]:
        api_key = get_secret(candidate)
        if api_key:
            key_name = candidate
            break
    if not api_key:
        print(f"DAYTONA_PROBE account={args.account} key_present=false tried={','.join(KEY_ENV[args.account])}")
        return 1
    print(f"DAYTONA_PROBE account={args.account} key_present=true key_name={key_name}")

    client = Daytona(DaytonaConfig(api_key=api_key, api_url=API_URL, target=TARGET))
    sandbox = None
    created = False
    try:
        if args.image == "snapshot":
            # The provider's pre-build path: build the declared Dockerfile once into a named snapshot, then
            # start the sandbox from it. This is the mode an account without declarative builds needs.
            snapshot_name = f"teacher-fleet-probe-{uuid.uuid4().hex[:12]}"
            client.snapshot.create(
                CreateSnapshotParams(
                    name=snapshot_name,
                    image=Image.from_dockerfile(PROBE_DOCKERFILE),
                    resources=Resources(cpu=PROBE_CPUS, memory=PROBE_MEMORY_GB, disk=PROBE_DISK_GB),
                )
            )
            deadline = time.monotonic() + SNAPSHOT_BUILD_TIMEOUT_SECONDS
            state = ""
            while time.monotonic() < deadline:
                record = client.snapshot.get(snapshot_name)
                state = str(record.state).lower()
                if "active" in state:
                    break
                if "error" in state or "fail" in state:
                    raise RuntimeError(f"snapshot build ended {state}")
                time.sleep(SNAPSHOT_POLL_SECONDS)
            print(f"DAYTONA_PROBE account={args.account} image=snapshot build={state}")
            sandbox = client.create(
                CreateSandboxFromSnapshotParams(snapshot=snapshot_name), timeout=CREATE_TIMEOUT_SECONDS
            )
            created = True
            print(f"DAYTONA_PROBE account={args.account} image=snapshot create=ok sandbox_id_present={bool(sandbox.id)}")
            try:
                client.delete(sandbox, timeout=DELETE_TIMEOUT_SECONDS, wait=True)
                print(f"DAYTONA_PROBE account={args.account} image=snapshot delete=ok")
            except Exception as error:  # noqa: BLE001 - message never printed
                print(f"DAYTONA_PROBE account={args.account} image=snapshot delete=failed kind={_error_kind(error)}")
            try:
                client.snapshot.delete(record)
                print(f"DAYTONA_PROBE account={args.account} image=snapshot snapshot_deleted=ok")
            except Exception as error:  # noqa: BLE001 - message never printed
                print(f"DAYTONA_PROBE account={args.account} image=snapshot snapshot_deleted=failed kind={_error_kind(error)}")
            return 0
        if args.image == "dockerfile":
            image_arg = Image.from_dockerfile(PROBE_DOCKERFILE)
        elif args.image == "registry":
            image_arg = PROBE_REGISTRY_IMAGE
        else:
            image_arg = Image.debian_slim()
        params = CreateSandboxFromImageParams(
            image=image_arg,
            resources=Resources(cpu=PROBE_CPUS, memory=PROBE_MEMORY_GB, disk=PROBE_DISK_GB),
        )
        sandbox = client.create(params, timeout=CREATE_TIMEOUT_SECONDS)
        created = True
        print(f"DAYTONA_PROBE account={args.account} image={args.image} create=ok sandbox_id_present={bool(sandbox.id)}")
    except Exception as error:  # noqa: BLE001 - the verdict is the point; the message is never printed
        print(f"DAYTONA_PROBE account={args.account} image={args.image} create=failed kind={_error_kind(error)}")
    if created:
        try:
            client.delete(sandbox, timeout=DELETE_TIMEOUT_SECONDS, wait=True)
            print(f"DAYTONA_PROBE account={args.account} delete=ok")
        except Exception as error:  # noqa: BLE001 - same reason
            print(f"DAYTONA_PROBE account={args.account} delete=failed kind={_error_kind(error)}")
    return 0 if created else 1


if __name__ == "__main__":
    sys.exit(main())
