# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe Daytona EVAL org declarative build and Lean v4.34.1 compile/replay at storage_mb=10240."""

import asyncio
import logging

from rigging.secrets import require_secret
from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import Command, MachineSpec, NetworkPolicy

from experiments.post_training.task_curation.datasets.lean.proofs import lean_kernel_docker_build


async def run_probe() -> None:
    api_key = require_secret("DAYTONA_EVAL_API_KEY")
    factory = DaytonaMachineFactory(
        api_key=api_key,
        image_build=DaytonaImageBuild.DECLARATIVE,
        create_timeout=1200.0,
    )
    spec = MachineSpec(
        source=lean_kernel_docker_build(),
        workdir="/work",
        cpus=4,
        memory_mb=8192,
        storage_mb=10240,
        network=NetworkPolicy.DENY,
        startup_timeout=1200.0,
    )
    async with ShellboxContext((factory,)) as machines:
        logging.info("Allocating Daytona sandbox (4 CPU, 8 GiB RAM, 10 GiB disk)...")
        async with machines.allocate_machine(spec) as machine:
            logging.info("Sandbox allocated! Running Lean compile + disk check...")
            res = await machine.run(
                Command(
                    (
                        "/bin/bash",
                        "-lc",
                        "df -h / && lean --version && "
                        "printf 'import Mathlib\\ntheorem t : 1 + 1 = 2 := by norm_num\\n' > /work/Main.lean && "
                        "lean /work/Main.lean && echo COMPILE_OK",
                    ),
                    cwd="/work",
                    timeout=180.0,
                )
            )
            logging.info("Exit=%s\nSTDOUT:\n%s\nSTDERR:\n%s", res.exit_code, res.stdout.decode(), res.stderr.decode())
            if res.exit_code != 0 or b"COMPILE_OK" not in res.stdout:
                raise RuntimeError(f"Lean probe failed: exit={res.exit_code}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    asyncio.run(run_probe())
