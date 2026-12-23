"""Assemble the shard ledger from the runners' per-shard records.

Each runner writes ``<out-root>/ledger/<shard-id>.json`` as a shard starts and finishes. This syncs that
prefix locally and writes ``ledger.csv`` beside STATUS.md with the columns the coordinator reads:
shard_id, teacher, region, root, state, rows_written, failures.

    ./with-s3.sh uv run python sync_ledger.py
"""

import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

OUT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic"
LANE = Path(__file__).parent
LEDGER = LANE / "ledger.csv"
COLUMNS = ("shard_id", "teacher", "region", "root", "state", "rows_written", "failures")
EXTRA = ("pass", "endpoint", "org", "tasks", "wall_seconds", "updated_at")


def fetch(destination: Path) -> None:
    """Copy the ledger prefix down, tolerating an absent prefix."""
    subprocess.run(
        ["uv", "run", "fsutil", "rsync", f"{OUT_ROOT}/ledger/", str(destination) + "/"],
        check=True,
        capture_output=True,
        text=True,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        staging = Path(directory)
        fetch(staging)
        rows = []
        for path in sorted(staging.rglob("*.json")):
            rows.append(json.loads(path.read_text()))
    rows.sort(key=lambda row: (str(row.get("teacher")), str(row.get("region")), -int(row.get("pass") or 0), row["shard_id"]))
    with LEDGER.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS + EXTRA, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    complete = sum(1 for row in rows if row["state"] == "complete")
    partial = sum(1 for row in rows if row["state"] == "partial")
    running = sum(1 for row in rows if row["state"] == "running")
    tasks = sum(int(row.get("rows_written") or 0) for row in rows)
    print(
        json.dumps(
            {
                "shards": len(rows),
                "complete": complete,
                "partial": partial,
                "running": running,
                "tasks_written": tasks,
                "ledger": str(LEDGER),
            },
            indent=1,
        )
    )
    shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
