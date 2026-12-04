# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reserve the next unstarted trial so the previous, fixed-size pool drains."""

import asyncio
import fcntl
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path("logbooks/12757-swe-rebench-v2-prs").resolve()))
from replay_exact_a import ROOT, dispatch, jobs


def main():
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("shellbox.backends.daytona.lifecycle")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with (ROOT / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            for item, _profile, repeat, agent, suffix in jobs():
                number = item["instance_id"].rsplit("-", 1)[1]
                directory = ROOT / f"p12757{suffix}-{number}-{agent}-{repeat}"
                try:
                    directory.mkdir()
                except FileExistsError:
                    continue
                marker = directory / "reserved-for-eight-worker-handover"
                marker.touch(exist_ok=False)
                print(f"Reserved {directory.name}; waiting for existing controls to finish", flush=True)
                break
            else:
                raise RuntimeError("No unstarted trials remain to reserve")
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker.unlink()
            directory.rmdir()
        print("Prior pool released the lock; starting eight-way dispatch", flush=True)
        asyncio.run(dispatch(8))


if __name__ == "__main__":
    main()
