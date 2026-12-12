# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert bounded Iris attempt-time CSV into measured eight-H100 task-runtime costs."""

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups: dict[str, list[dict]] = {}
    with args.attempts.open(newline="") as source:
        for row in csv.DictReader(source):
            task = row["task_id"]
            size = "0.8B" if "-bootstrap-" in task else "2B" if "-2b-" in task else "4B"
            assert "-bootstrap-" in task or "-2b-" in task or "-4b-" in task
            assert int(row["state"]) in (4, 5, 6), "Collect costs only after the attempt is terminal"
            device = json.loads(row["res_device_json"])["gpu"]
            assert device == {"variant": "H100", "count": 8}
            started, finished = int(row["started_at_ms"]), int(row["finished_at_ms"])
            assert 0 < started <= finished
            groups.setdefault(size, []).append(
                {
                    "task": task,
                    "attempt": int(row["attempt_id"]),
                    "state": int(row["state"]),
                    "started_at_ms": started,
                    "finished_at_ms": finished,
                    "gpus": 8,
                    "task_runtime_gpu_hours": (finished - started) * 8 / 3_600_000,
                }
            )
    assert groups, "No attempt records were provided"
    output = {}
    for size, rows in groups.items():
        fits = [row for row in rows if "-fit-" in row["task"]]
        assert fits
        retained = (
            [row for row in fits if "bootstrap-v3/" in row["task"] or "bootstrap-v4/" in row["task"]]
            if size == "0.8B"
            else fits
        )
        output[size] = {
            "measurement": "Iris attempt started-to-finished runtime times requested GPUs; excludes queueing",
            "retained_lineage_fit_task_gpu_hours": sum(row["task_runtime_gpu_hours"] for row in retained),
            "all_fit_task_gpu_hours_including_failed_trials": sum(row["task_runtime_gpu_hours"] for row in fits),
            "all_listed_task_gpu_hours": sum(row["task_runtime_gpu_hours"] for row in rows),
            "attempts": rows,
        }
    args.output.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
