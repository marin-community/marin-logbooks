# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read bounded diagnostic counters from the one sandbox created by the Lighthouse control."""

import asyncio
import json
import os
from pathlib import Path

from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL, DaytonaConnection

root = Path(__file__).resolve().parent
trial = root / "p12757deadline-8529-oracle-1"
events = [json.loads(line[line.index("{") :]) for line in (trial / "lifecycle.log").read_text().splitlines()]
(created,) = [e for e in events if e["event"] == "created"]
command = """date -u
if test -x /testbed/node_modules/.bin/jest; then echo local_jest=present; else echo local_jest=absent; fi
ps -eo comm | sort | uniq -c | grep -E 'node|jest|npm|yarn|chrome' | head -20
printf 'jest_worker_processes='
ps -eo comm=,args= | awk '$1=="node" && /jest-worker.*processChild/ {n++} END {print n+0}'
for counter in cpu.max memory.current memory.max; do
 if test -r "/sys/fs/cgroup/$counter"; then printf '%s=' "$counter"; cat "/sys/fs/cgroup/$counter"; fi
done
for f in /logs/verifier/test_output.log /logs/verifier/test_patch_apply.log; do
 if test -f "$f"; then wc -c "$f"; fi
done
if test -r /logs/verifier/test_output.log; then
 awk '/^PASS / {p++} /^FAIL / {f++}
 END {print "completed_suite_lines",p+0,"PASS",f+0,"FAIL"}' /logs/verifier/test_output.log
fi
for f in /root/.npm/_logs/*-debug*.log; do
 if test -f "$f"; then awk '/verbose (exit|code) |error code [A-Z_]+$/ {print $2,$3,$4}' "$f" | tail -3; fi
done
"""


async def main():
    async with DaytonaConnection(
        os.environ["DAYTONA_DATA_API_KEY"], DEFAULT_DAYTONA_API_URL, "us"
    ).client_factory()() as client:
        sandbox = await client.get(created["sandbox_id"])
        result = await sandbox.process.exec(command, timeout=15)
        print(result.result)


asyncio.run(main())
