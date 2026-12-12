# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Resolve Harbor populations and retain task digests without task contents."""

import argparse
import asyncio
import json
from pathlib import Path

import yaml
from harbor.models.job.config import JobConfig
from harbor.tasks.client import TaskClient
from harbor.tasks.packager import Packager

ROOT = Path(__file__).parent


async def freeze(check: bool) -> None:
    cohorts = {}
    pins = {}
    client = TaskClient()
    for path in sorted((ROOT / "harbor").glob("*.yaml")):
        config = JobConfig.model_validate(yaml.safe_load(path.read_text()))
        tasks = await config.datasets[0].get_task_configs()
        downloaded = await client.download_tasks([task.get_task_id() for task in tasks])
        records = []
        for task, result in zip(tasks, downloaded.results, strict=True):
            identity = task.get_task_id()
            content_hash, _ = Packager.compute_content_hash(result.path)
            records.append(
                {
                    "task_id": identity.get_name(),
                    "content_hash": content_hash,
                    "git_url": task.git_url,
                    "git_commit_id": result.resolved_git_commit_id or task.git_commit_id,
                }
            )
        records.sort(key=lambda x: x["task_id"])
        cohorts[path.stem] = [row["task_id"] for row in records]
        pins[path.stem] = {
            "dataset": config.datasets[0].model_dump(mode="json", exclude_none=True),
            "tasks": records,
            "count": len(records),
            "trials_per_task": config.n_attempts,
        }
    if check:
        if cohorts != json.loads((ROOT / "cohorts.json").read_text()) or pins != json.loads(
            (ROOT / "task-pins.json").read_text()
        ):
            raise ValueError("Harbor task population or content changed from the frozen pins")
    else:
        (ROOT / "cohorts.json").write_text(json.dumps(cohorts, indent=2) + "\n")
        (ROOT / "task-pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    print(json.dumps({name: len(tasks) for name, tasks in cohorts.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    asyncio.run(freeze(parser.parse_args().check))
