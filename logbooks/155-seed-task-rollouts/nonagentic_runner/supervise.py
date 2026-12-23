"""Keep the slot jobs alive: requeue any slot whose job died with work left, then refresh the ledger.

Iris retries preemption and failures on its own, so this only acts when a slot's root has reached a
terminal state while its queue still has shards without a complete record. A shard is complete when the
ledger says so, whichever job ran it, so a requeue never depends on the root that wrote it. Resubmitting
the same queue is safe: completed shards are skipped from their parquet, and partial ones resume where
they stopped.

    uv run python supervise.py --out-root s3://.../nonagentic
"""

import argparse
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import JobName
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

LANE_DIR = Path("/Users/benfeuer/Documents/experiments/active/seed-rollouts/nonagentic-runner")
MARIN_REPO = Path("/Users/benfeuer/Documents/marin-worktrees/seed-chat-fix")
LEDGER = Path(__file__).with_name("ledger.py")
SUBMIT = Path(__file__).with_name("submit.py")
DEFAULT_OUT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic_chat"
RUNNING_STATES = {"running", "pending"}


def complete_shards(ledger: Path) -> set[str]:
    if not ledger.exists():
        return set()
    rows = pq.read_table(ledger, columns=["shard_id", "state"]).to_pylist()
    return {row["shard_id"] for row in rows if row["state"] == "complete"}


def unfinished_slots(out_root: str, ledger: Path, roots: dict[str, str]) -> dict[str, int]:
    """Shards each slot still owes, from its queue and the ledger's complete set."""
    done = complete_shards(ledger)
    remaining: dict[str, int] = {}
    for slot in roots:
        queue = json.loads(StoragePath(f"{out_root}/queues/{slot}.json").read_text())
        remaining[slot] = sum(1 for shard in queue["shards"] if shard["shard_id"] not in done)
    return remaining


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--roots", default=str(LANE_DIR / "roots.json"))
    parser.add_argument("--skip-ledger", action="store_true")
    arguments = parser.parse_args()

    configure_coreweave_s3()
    if not arguments.skip_ledger:
        subprocess.run(["uv", "run", "python", str(LEDGER), "--out-root", arguments.out_root],
                       check=True, cwd=MARIN_REPO)
    roots = json.loads(Path(arguments.roots).read_text())
    remaining = unfinished_slots(arguments.out_root, LANE_DIR / "ledger.parquet", roots)
    requeue: list[str] = []
    with connect_controller(config_file=MARIN_REPO / "lib/iris/config/marin.yaml", cluster_name="marin") as endpoint:
        client = IrisClient.remote(endpoint.url, workspace=MARIN_REPO, credentials=endpoint.credentials)
        for slot, root in sorted(roots.items()):
            state = str(client.job_state(JobName.from_string(root)))
            if state in RUNNING_STATES:
                continue
            if not remaining.get(slot):
                print(f"{slot}: {state}, every shard complete")
                continue
            print(f"{slot}: {root} {state} with {remaining[slot]} shards incomplete; requeueing")
            requeue.append(slot)
    if requeue:
        for slot in requeue:
            del roots[slot]
        Path(arguments.roots).write_text(json.dumps(roots, indent=1) + "\n")
        subprocess.run(
            ["uv", "run", "python", str(SUBMIT), "--out-root", arguments.out_root,
             "--roots", arguments.roots, "--slots", *requeue],
            check=True, cwd=MARIN_REPO,
        )
    print(f"supervised {len(roots)} slots; requeued {len(requeue)}")


if __name__ == "__main__":
    main()
