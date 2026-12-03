# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the selected frozen controls serially, checking teardown before each new sandbox."""

import argparse
import json
import subprocess
import sys
from collections import Counter

from inventory import HERE, OUT
from read_control import evidence


def complete(directory):
    log = directory / "lifecycle.log"
    if not log.is_file():
        return False
    events = [json.loads(line[line.index("{") :]) for line in log.read_text().splitlines()]
    requested = {e["requested_name"] for e in events if e["event"] == "create_requested"}
    released = {e["requested_name"] for e in events if e["event"] in ("deleted", "absent")}
    return bool(requested) and requested == released


def run(instances):
    root = OUT / "replay" / "attempt-1"
    for item in instances:
        key = item["instance_id"]
        for repeat in (1, 2):
            for agent in ("nop", "oracle"):
                name = f"p12757-{key.rsplit('-', 1)[1]}-{agent}-{repeat}"
                directory = root / name
                result = directory / "results" / name
                if not directory.exists():
                    unfinished = [d.name for d in root.iterdir() if d.is_dir() and not complete(d)]
                    if unfinished:
                        raise RuntimeError(f"Prior sandbox needs reconciliation: {unfinished}")
                    subprocess.run([sys.executable, str(HERE / "run_control.py"), key, agent, str(repeat)], check=True)
                if not complete(directory):
                    raise RuntimeError(f"Check sandbox teardown for {name}")
                record = evidence(result, key, agent)
                (directory / "observations.json").write_text(json.dumps(record, indent=2) + "\n")
                print(
                    name,
                    record["outcome"],
                    record["reward"],
                    {k: dict(Counter(record.get(k, {}).values())) for k in ("f2p", "p2p")},
                    flush=True,
                )
                if record["exception"] or record["outcome"] == "missing_test_results":
                    raise RuntimeError(f"Inspect {name} before spending on the next control")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection", choices=["first", "remaining"])
    args = p.parse_args()
    items = json.loads((HERE / "pilot.json").read_text())["sample"]
    run(items[:1] if args.selection == "first" else items[1:])
