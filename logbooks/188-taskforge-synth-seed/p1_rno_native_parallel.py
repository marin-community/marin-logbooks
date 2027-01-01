# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Share the raised RNO native permit budget across independent families."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from p1_driver import CHAT
from p1_rno_resize import wait_for_writer

FAMILY_WORKERS = 4
PERMITS_PER_WORKER = 6


def run_family(family, root, runtime, teachers):
    runner = Path(__file__).with_name("p1_rno_native_remaining.py")
    command = [
        sys.executable, "_taskforge188/run_east.py", "--main", str(runner), root, runtime,
        *teachers, str(PERMITS_PER_WORKER), family,
    ]
    return family, subprocess.run(command, check=False).returncode


def main():
    root, runtime, previous = sys.argv[1:4]
    teachers = sys.argv[4:6]
    wait_for_writer(previous)
    families = tuple(sys.argv[6:]) or CHAT
    if len(families) != len(set(families)) or any(family not in CHAT for family in families):
        raise ValueError("Native wave requires distinct recognized chat families")
    print("P1_NATIVE_PARALLEL_PERMITS", FAMILY_WORKERS * PERMITS_PER_WORKER, len(families), flush=True)
    with ThreadPoolExecutor(max_workers=FAMILY_WORKERS) as executor:
        outcomes = dict(executor.map(lambda family: run_family(family, root, runtime, teachers), families))
    print("P1_NATIVE_PARALLEL_OUTCOMES", outcomes, flush=True)
    if any(outcomes.values()):
        raise RuntimeError(f"Native family workers failed: {outcomes}")


if __name__ == "__main__":
    main()
