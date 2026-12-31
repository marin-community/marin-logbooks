# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a fresh desk release with ticket write checks and atomic rescheduling."""

import argparse
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.harness.office.desk import INTERFACE, DeskProvider, DeskSetup
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import FRESH_DIGEST, desk_catalog
from experiments.post_training.festival.corpus import state_task


def atomic_task(task: TaskSpec) -> TaskSpec:
    """Derive the allowed ticket writes from the private before and after records."""
    source = task.environment_requirements.tool_providers["festival"]
    setup = DeskSetup.model_validate(source.initial_state)
    message = task.context.events[0]
    if setup.change_policy != "final" or not isinstance(message, TextMessage):
        raise ValueError("Expected an original final-state desk task")
    expected = task.grader.parameters["expected"]
    assert isinstance(expected, dict) and isinstance(expected["tickets"], dict)
    initial = setup.records.canonical()["tickets"]
    written = sorted(key for key, ticket in initial.items() if expected["tickets"][key] != ticket)
    updated = state_task(
        task.id,
        message.content,
        INTERFACE,
        DeskProvider(),
        setup.model_copy(update={"change_policy": "atomic"}).model_dump(mode="json"),
        {"records": expected, "revised": False, "written_tickets": written},
        task.labels,
        dataset="desk",
        version="desk-fresh-atomic-v1",
    )
    if updated.context != task.context or updated.interaction_tools != task.interaction_tools:
        raise ValueError("Solver inputs changed")
    return updated


def build(archive: Path, output: Path):
    tasks = desk_catalog(archive, FRESH_DIGEST)
    table = pa.table({"task_spec": [atomic_task(task).model_dump_json() for task in tasks.values()]})
    with output.open("xb") as stream:
        pq.write_table(table, stream, compression="zstd")
    assert pq.read_table(output).equals(table)
    print(len(tasks), "tasks", sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.output)
