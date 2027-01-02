# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish exact accepted P1 TaskSpecs without requiring Workpiece decoding."""

import argparse
import json
import shutil
from collections import Counter
from hashlib import sha256
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from p1_1425_digest_roster import roster_workpiece, seal
from p1_decon import write
from p1_monitor import TARGETS
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import TaskSpec
from taskforge.driver import WORKPIECE, difficulty_receipt
from taskforge.model.workpiece import Terminal

SCHEMA = pa.schema(
    [
        ("task_spec", pa.string()),
        ("task_sha256", pa.string()),
        ("submission_sha256", pa.string()),
        ("phase", pa.string()),
        ("family", pa.string()),
        ("slot", pa.string()),
        ("path", pa.string()),
        ("source_task_id", pa.string()),
        ("difficulty_json", pa.string()),
    ]
)


def project(pilot, entries):
    for entry in entries:
        piece = WORKPIECE.validate_json(roster_workpiece(pilot, entry["workpiece"]).read_bytes())
        submission = piece.submission
        if piece.terminal != Terminal.ACCEPTED or submission is None or submission.digest != entry["final_digest"]:
            raise ValueError(f"Accepted submission changed for {entry['slot']}")
        release_identity = sha256(f"{entry['slot']}:{submission.digest}".encode()).hexdigest()
        task = submission.task.model_copy(update={"id": f"taskforge-188-{release_identity}"}).model_dump_json()
        yield {
            "task_spec": task,
            "task_sha256": sha256(task.encode()).hexdigest(),
            "submission_sha256": submission.digest,
            "phase": entry["phase"],
            "family": entry["family"],
            "slot": entry["slot"],
            "path": entry["slot"],
            "source_task_id": submission.task.id,
            "difficulty_json": json.dumps(difficulty_receipt(piece.difficulty), sort_keys=True),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("roster", type=StoragePath, nargs="?")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--require-complete", action="store_true", help="Export the completed P1 roster")
    modes.add_argument("--sealed", action="store_true", help="Export every accepted task in a sealed pilot")
    args = parser.parse_args()
    if args.sealed and args.roster is None:
        parser.error("--sealed requires the immutable release roster")
    pilot, runtime = args.pilot, args.runtime
    if args.roster is not None:
        roster = args.roster
        data = roster.read_bytes()
        roster_sha = sha256(data).hexdigest()
        if roster.name != f"{roster_sha}.json":
            raise ValueError("The supplied source roster does not match its content address")
        source = json.loads(data)
    else:
        roster, roster_sha, source = seal(pilot)
    entries = source["items"]
    if args.require_complete and (
        source["roster_status"] != "complete" or Counter(row["phase"] for row in entries) != TARGETS
    ):
        raise ValueError("The final P1 export requires a complete roster")
    if args.sealed and (
        source.get("release_status") != "sealed"
        or Counter(row["phase"] for row in entries) != {
            phase: group["accepted"] for phase, group in source["counts"].items()
        }
        or any(not row.get("difficulty") or not row.get("receipts") for row in entries)
    ):
        raise ValueError("The sealed P1 export requires the full accepted release roster and evidence")
    output = pilot / "rl-exports"
    with TemporaryDirectory(prefix="p1-rl-export-") as directory:
        local = Path(directory) / "tasks.parquet"
        with pq.ParquetWriter(local, SCHEMA, compression="zstd") as writer:
            for batch in batched(project(pilot, entries), 24):
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
        file_sha = file_sha256(StoragePath(str(local)))
        target = output / file_sha / "tasks.parquet"
        if not target.exists():
            with local.open("rb") as previous, target.open("wb") as current:
                shutil.copyfileobj(previous, current, 8 * 1024 * 1024)
        if file_sha256(target) != file_sha:
            raise ValueError("The immutable RL export checksum did not survive readback")
    seen, task_ids, modes = set(), set(), Counter()
    with target.open("rb") as stream:
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=24):
            for row in batch.to_pylist():
                if row["slot"] in seen or sha256(row["task_spec"].encode()).hexdigest() != row["task_sha256"]:
                    raise ValueError("The RL export contains duplicated or modified task rows")
                task = TaskSpec.model_validate_json(row["task_spec"])
                if task.id in task_ids:
                    raise ValueError("Duplicate TaskSpec ID in the RL delivery")
                task_ids.add(task.id)
                modes[row["family"], getattr(task.grader, "mode", task.grader.kind)] += 1
                seen.add(row["slot"])
    if seen != {row["slot"] for row in entries}:
        raise ValueError("The export did not preserve the exact accepted roster")
    receipt = {
        "uri": str(target),
        "sha256": file_sha,
        "source_roster_uri": str(roster),
        "source_roster_sha256": roster_sha,
        "rows": len(entries),
        "counts": source["counts"],
        "roster_status": source["roster_status"],
        "release_status": source.get("release_status"),
        "p1_runtime_commit": runtime,
        "packet_sha256": source["packet_sha256"],
        "unique_task_ids": len(task_ids),
        "delivery_identity": "taskforge-188-<sha256 of pilot slot and accepted submission digest>",
        "judge_connection": {
            "provider": "Together",
            "base_url": "https://api.together.ai/v1",
            "model": "zai-org/GLM-5.3-Flash",
            "secret_ref": "secret/tasks/users/me/evals",
        },
        "modes": {f"{family}/{mode}": count for (family, mode), count in sorted(modes.items())},
    }
    write(target.parent / "receipt.json", receipt)
    if not (args.require_complete or args.sealed):
        write(output / "snowball-1500-canonical-receipt.json", receipt)
    print("P1_1500_RL_EXPORT", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
