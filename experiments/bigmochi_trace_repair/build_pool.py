# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the repair pool: failed Big Mochi training attempts on the 964 Hard Tasks.

Reads the local inspection exports and writes ``pool.parquet`` next to them. Infrastructure-only
failures are removed: the model did not go off course there. Agent timeouts, length stops and empty
submissions stay in scope.
"""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

INSPECTION = Path(os.environ.get("TRACE_REPAIR_INSPECTION_DIR", "trace-repair-data/inspection"))
ATTEMPTS = INSPECTION / "failed-traces/all_train_attempts.parquet"
SOLVED_UNDER_HALF = INSPECTION / "hard-tasks/solved_under_half.parquet"
NEVER_SOLVED = INSPECTION / "never-solved-all/hublot_tasks.csv"
VERDICTS = INSPECTION / "never-solved-all/all_verdicts.csv"
OUTPUT = Path(__file__).with_name("pool.parquet")

INFRA_OUTCOMES = frozenset({"unavailable", "infra_error"})
INFRA_ERROR_TYPES = frozenset(
    {
        "TaskMachineError",
        "VerifierRuntimeError",
        "VerifierTimeoutError",
        "DaytonaOutputUnavailable",
        "EnvironmentStartTimeoutError",
        "MachineDiskFull",
        "ConnectionError",
        "OSError",
    }
)


def task_set() -> dict[str, str]:
    """Return ``{task_id: family}`` for the 964 Hard Tasks."""
    tasks: dict[str, str] = {}
    for row in pq.read_table(SOLVED_UNDER_HALF, columns=["task_id", "family"]).to_pylist():
        tasks[row["task_id"]] = row["family"]
    with NEVER_SOLVED.open() as handle:
        next(handle)
        for line in handle:
            task_id, family = line.split(",", 2)[:2]
            tasks.setdefault(task_id, family)
    return tasks


def main() -> None:
    tasks = task_set()
    attempts = pq.read_table(ATTEMPTS)
    table = attempts.join(pa.table({"task_id": list(tasks), "pool_family": list(tasks.values())}), "task_id")
    in_tasks = table.filter(pc.is_in(table["task_id"], value_set=pa.array(list(tasks))))
    unsolved = in_tasks.filter(pc.less(in_tasks["reward"], 1.0))
    infra = pc.or_(
        pc.is_in(unsolved["outcome_status"], value_set=pa.array(sorted(INFRA_OUTCOMES))),
        pc.is_in(unsolved["error_type"], value_set=pa.array(sorted(INFRA_ERROR_TYPES))),
    )
    pool = unsolved.filter(pc.invert(infra))
    counts = {
        "tasks": len(tasks),
        "attempts_in_tasks": in_tasks.num_rows,
        "unsolved": unsolved.num_rows,
        "infra_only": unsolved.num_rows - pool.num_rows,
        "pool": pool.num_rows,
    }
    print(counts)
    assert pc.equal(pc.count_distinct(pool["family"]), pc.count_distinct(pool["pool_family"])).as_py()
    frames = pool.group_by("pool_family").aggregate([("task_id", "count")])
    print(frames.sort_by("task_id_count").to_pandas().to_string(index=False))
    family_index = pool.column_names.index("family")
    pool = pool.set_column(family_index, "family", pool["pool_family"]).drop_columns(["pool_family"])
    pq.write_table(pool, OUTPUT)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
