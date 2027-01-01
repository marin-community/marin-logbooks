# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualify the Snowball mixture's regional, admitted task inputs."""

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from pathlib import PurePosixPath

from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.fingerprints import deduplication_key
from taskforge.model.workpiece import WORKPIECE, Terminal

from experiments.post_training.task_curation.selection import _grader_kind, _parquet_rows

REGION = "s3://marin-us-east-02a/"
TASKFORGE_ROSTER_SHA256 = "a230994eacfef2e9ae0461aee29107fef1376dd8e63814654f80718fccd4bba2"
TASKFORGE_PHASE_COUNTS = {"agentic": 100, "chat": 535}
ATLAS_TASK_COLUMN = "task_json"


@dataclass(frozen=True)
class RegionalTask:
    """A task with the training cohort and family fixed by the admitted input."""

    task: TaskSpec
    cohort: str
    family: str


def accepted_taskforge(roster_path: str, workpiece_root: str) -> tuple[RegionalTask, ...]:
    """Verify each accepted workpiece against the coordinator's immutable roster."""
    raw = StoragePath(roster_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TASKFORGE_ROSTER_SHA256:
        raise ValueError("Unexpected Taskforge acceptance roster digest")
    items = json.loads(raw)["items"]
    if Counter(item["phase"] for item in items) != TASKFORGE_PHASE_COUNTS:
        raise ValueError("Unexpected Taskforge acceptance phase counts")
    if len({item["final_digest"] for item in items}) != len(items):
        raise ValueError("Taskforge acceptance snapshot contains duplicate workpiece digests")
    base = StoragePath(workpiece_root)

    def read(item: dict[str, str]) -> RegionalTask:
        relative = PurePosixPath(item["workpiece"])
        if not relative.parts or relative.is_absolute() or ".." in relative.parts or ":" in relative.parts[0]:
            raise ValueError("Unexpected workpiece path shape in the pinned roster")
        try:
            workpiece = WORKPIECE.validate_json((base / str(relative)).read_bytes())
        except ValidationError:
            raise ValueError(f"Invalid accepted workpiece in {item['family']}") from None
        submission = workpiece.submission
        if submission is None or workpiece.terminal is not Terminal.ACCEPTED:
            raise ValueError(f"Roster row is no longer accepted in {item['family']}")
        if submission.digest != item["final_digest"]:
            raise ValueError(f"Accepted workpiece digest changed in {item['family']}")
        return RegionalTask(submission.task, "taskforge-swe", item["family"])

    with ThreadPoolExecutor(max_workers=12) as pool:
        return tuple(pool.map(read, items))


def atlas_tasks(path: str, cohort: str, family: str, *, expected: int) -> Iterator[RegionalTask]:
    """Read admitted Atlas training TaskSpecs without rebuilding source data."""
    count = 0
    columns = (ATLAS_TASK_COLUMN, "intended_use")
    for row in _parquet_rows(StoragePath(path), *columns):
        if row["intended_use"] != "train":
            raise ValueError(f"Non-training row in the admitted {family} artifact")
        try:
            task = TaskSpec.model_validate_json(row[ATLAS_TASK_COLUMN])
        except ValidationError:
            raise ValueError(f"Invalid TaskSpec in the admitted {family} artifact at row {count}") from None
        count += 1
        yield RegionalTask(task, cohort, family)
    if count != expected:
        raise ValueError(f"Read {count} {family} rows, expected {expected}")


def drop_taskforge_duplicates(
    candidates: Iterable[RegionalTask], taskforge: Iterable[RegionalTask]
) -> Iterator[RegionalTask]:
    """Keep Taskforge's versions when an admitted row repeats the same task or conversation."""
    kept_ids = set()
    kept_contracts = set()
    kept_conversations = set()
    for entry in taskforge:
        kept_ids.add(entry.task.id)
        kept_contracts.add(deduplication_key(entry.task))
        kept_conversations.add(canonical_sha256(entry.task.context.model_dump(mode="json")))
    for entry in candidates:
        if (
            entry.task.id not in kept_ids
            and deduplication_key(entry.task) not in kept_contracts
            and canonical_sha256(entry.task.context.model_dump(mode="json")) not in kept_conversations
        ):
            yield entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True)
    parser.add_argument("--workpiece-root", required=True)
    parser.add_argument("--ordinality", required=True)
    parser.add_argument("--swe-rebench", required=True)
    args = parser.parse_args()
    if "IRIS_OUTPUT_DIR" not in os.environ or any(
        not path.startswith(REGION) for path in (args.roster, args.workpiece_root, args.ordinality, args.swe_rebench)
    ):
        parser.error("Run in East 02A Iris against regional task inputs")

    taskforge = accepted_taskforge(args.roster, args.workpiece_root)
    ordinal_count, swe_count = 5585, 7207
    ordinality = atlas_tasks(args.ordinality, "ordinality", "ordinal-binding", expected=ordinal_count)
    swe = atlas_tasks(args.swe_rebench, "taskforge-swe", "swe-rebench", expected=swe_count)
    retained_ordinality = drop_taskforge_duplicates(ordinality, (entry for entry in taskforge if entry.family == "mrcr"))
    retained_swe = drop_taskforge_duplicates(swe, taskforge)
    counts = Counter(
        (entry.cohort, entry.family, _grader_kind(entry.task).value)
        for entry in chain(taskforge, retained_ordinality, retained_swe)
    )
    print(
        json.dumps(
            {
                "taskforge_sha256": TASKFORGE_ROSTER_SHA256,
                "removed_ordinality_taskforge_duplicates": (
                    ordinal_count - sum(count for (_, family, _), count in counts.items() if family == "ordinal-binding")
                ),
                "removed_swe_taskforge_duplicates": (
                    swe_count - sum(count for (_, family, _), count in counts.items() if family == "swe-rebench")
                ),
                "families": [
                    {"cohort": cohort, "family": family, "grader": grader, "count": count}
                    for (cohort, family, grader), count in sorted(counts.items())
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
