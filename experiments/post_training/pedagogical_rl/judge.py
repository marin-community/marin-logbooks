# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run Marin's APPS and LiveCodeBench graders on disposable CPU evaluation workers."""

import asyncio
import json
import logging
import zlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.local.python_environment import resolve_python_environment
from shellbox.machine import Command, ExitReason, HostImage, MachineSpec, NetworkPolicy

SKYRL = Path("experiments/post_training/task_curation/datasets/skyrl")
BENCHMARKS = Path("experiments/evaluation/benchmarks")
LIMIT = 60
LOG = logging.getLogger(__name__)


def grader_factory(directory: Path) -> LocalMachineFactory:
    env = resolve_python_environment(directory, ("numpy==2.2.6", "pandas==2.3.3"), "3.12.13")
    return LocalMachineFactory(read_only=(env.root,), bin_dirs=(env.bin_dir,))


async def grade(
    factory: LocalMachineFactory, cases: dict | list, answer: str, *, on_deadline: Callable[[], None] | None = None
) -> bool:
    """Use fresh namespaces, no egress and one minute total per candidate."""
    files = [("/app/answer.txt", answer.encode())]
    if isinstance(cases, list):
        grader = BENCHMARKS / "livecodebench_grade.py"
        scorer = "livecodebench.py"
        files.append(("/tests/tests.json.zlib", zlib.compress(json.dumps(cases).encode())))
        config = {"per_test_timeout": 6, "deadline": LIMIT - 5}
    else:
        grader = SKYRL / "apps_grade.py"
        scorer = "apps_testing_util.py"
        config = {"input_output": cases}
    files.extend(
        [
            ("/tests/config.json", json.dumps(config).encode()),
            ("/tests/grade.py", grader.read_bytes()),
            (f"/tests/{scorer}", (SKYRL / "scorers" / scorer).read_bytes()),
        ]
    )
    spec = MachineSpec(
        HostImage(),
        workdir="/app",
        network=NetworkPolicy.DENY,
        cpus=1,
        memory_mb=4096,
        env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    guest = await factory.create(spec)
    try:
        await guest.upload_files(files)
        result = await guest.run(Command(("python3", "/tests/grade.py"), timeout=LIMIT, output_limit_bytes=1024))
        if result.reason == ExitReason.TIMED_OUT:
            LOG.warning("Candidate reached the total grading deadline")
            if on_deadline:
                on_deadline()
            return False
        if result.exit_code != 0 or result.stdout.strip() not in (b"1.0", b"0.0"):
            raise RuntimeError(f"Grader failed with {result.exit_code} ({result.reason})")
        return result.stdout.strip() == b"1.0"
    finally:
        await guest.close()


async def check(factory: LocalMachineFactory) -> None:
    """Check positive and negative examples through each complete grader before processing requests."""
    apps = {"inputs": ["2\n", "7\n"], "outputs": ["4\n", "14\n"]}
    live = [{"testtype": "stdin", "input": "2\n", "output": "4\n"}]
    for cases in (apps, live):
        for scale in (2, 3):
            correct = await grade(factory, cases, f"```python\nprint({scale} * int(input()))\n```")
            if correct != (scale == 2):
                raise RuntimeError(f"Bad verdict from {type(cases).__name__} grader on scale {scale}")
    LOG.info("Both graders passed positive and negative controls")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    with TemporaryDirectory() as root:
        asyncio.run(check(grader_factory(Path(root))))
