# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Create and close one Shellbox machine on Daytona through the production code path.

This is the faithful version of ``probe_daytona.py``: it drives ``DaytonaMachineFactory``, the class the
rollout harness uses, so a failure here is a failure of the same call the harness makes, not of a
reimplementation. It builds a two-line Dockerfile and exercises the selected image-build mode.

Prints verdict lines only: never the key, the environment, or an exception message.

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --cpu 2 --memory 8g --disk 20g \\
        --enable-extra-resources --secret-behavior isolate --secret-ref secret/tasks/users/me/rl \\
        --extra shellbox:daytona --egress-allow app.daytona.io:443 --egress-allow '*.app.daytona.io:443' \\
        -- python -c "$(cat probe_shellbox_daytona.py)" --account rl --image-build declarative
"""

import argparse
import asyncio
import pathlib
import tempfile
import sys

from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory
from shellbox.image import DockerfileSource
from shellbox.machine import MachineSpec, NetworkPolicy
from rigging.secrets import get_secret

KEY_ENV = {
    "data": ("DAYTONA_DATA_API_KEY",),
    "rl": ("DAYTONA_RL_API_KEY", "DAYTONA_API_KEY"),
    "eval": ("DAYTONA_EVAL_API_KEY",),
}
PROBE_DOCKERFILE = "FROM debian:bookworm-slim\nRUN echo sandbox-probe > /probe.txt\n"


def _key(account: str) -> tuple[str | None, str]:
    for candidate in KEY_ENV[account]:
        value = get_secret(candidate)
        if value:
            return value, candidate
    return None, ""


async def _probe(account: str, image_build: str, timeout: float) -> int:
    api_key, key_name = _key(account)
    if not api_key:
        print(f"SHELLBOX_PROBE account={account} key_present=false tried={','.join(KEY_ENV[account])}")
        return 1
    print(f"SHELLBOX_PROBE account={account} key_present=true key_name={key_name} image_build={image_build}")
    factory = DaytonaMachineFactory(
        DaytonaConnection(api_key=api_key).client_factory(),
        create_timeout=timeout,
        image_build=DaytonaImageBuild(image_build),
    )
    with tempfile.TemporaryDirectory(prefix="daytona-probe-") as directory:
        root = pathlib.Path(directory)
        (root / "Dockerfile").write_text(PROBE_DOCKERFILE)
        spec = MachineSpec(
            source=DockerfileSource(context=root, dockerfile=root / "Dockerfile"),
            cpus=1,
            memory_mb=2048,
            storage_mb=5120,
            network=NetworkPolicy.ALLOW,
            startup_timeout=timeout,
        )
        machine = None
        try:
            machine = await factory.create(spec)
            print(f"SHELLBOX_PROBE account={account} image_build={image_build} create=ok")
        except Exception as error:  # noqa: BLE001 - verdict only, message deliberately not printed
            print(f"SHELLBOX_PROBE account={account} image_build={image_build} create=failed kind={type(error).__name__}")
            return 1
        finally:
            if machine is not None:
                try:
                    await machine.close()
                    print(f"SHELLBOX_PROBE account={account} image_build={image_build} close=ok")
                except Exception as error:  # noqa: BLE001 - verdict only
                    print(
                        f"SHELLBOX_PROBE account={account} image_build={image_build} close=failed "
                        f"kind={type(error).__name__}"
                    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", default="rl", choices=tuple(KEY_ENV))
    parser.add_argument("--image-build", default="declarative", choices=("declarative", "snapshot"))
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()
    return asyncio.run(_probe(args.account, args.image_build, args.timeout))


if __name__ == "__main__":
    sys.exit(main())
