# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded restarts for an already staged preflight on a surviving host."""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time

from common import CODE, CONCURRENCY, RESERVE, ROOT, admission, read, save

RESTART_DELAYS = (30, 180)


def supervise(root, command, delays=RESTART_DELAYS, *, admit=admission):
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "supervision.json"
        if not path.exists():
            save(path, dict(limits=admit(root), restarts=[]))
        state = read(path)
        while True:
            bounds = admit(root)
            if bounds != state["limits"]:
                raise ValueError("Run limits changed")
            if (root / "pause").exists() or time.time() + RESERVE + 5 > bounds["deadline"]:
                return 2
            result = subprocess.run(command, env={**os.environ, "ROOT": str(root)})
            if result.returncode not in (-signal.SIGKILL, os.EX_TEMPFAIL):
                return result.returncode
            count = len(state["restarts"])
            if count >= len(delays) or (root / "pause").exists():
                return 2
            delay = delays[count]
            if time.time() + delay + RESERVE + 5 > bounds["deadline"]:
                return 2
            state["restarts"].append(dict(at=time.time(), exit_code=result.returncode, delay=delay))
            save(path, state)
            time.sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=CONCURRENCY)
    args = parser.parse_args()
    raise SystemExit(supervise(ROOT, [sys.executable, "-B", str(CODE / "batch.py"), "--workers", str(args.workers)]))
