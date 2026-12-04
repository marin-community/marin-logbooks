# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run the seed-zero supplement panel with a cumulative sandbox-time ceiling."""

import argparse
import asyncio
import json
import sys
import tarfile
import time
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.harbor.native_package import write_native_task

from experiments.post_training.task_curation.sample_qc import panel_task_runtimes
from experiments.post_training.task_curation.sample_qc_artifacts import SampleInventory

MAX_SECONDS = 154 * 60  # the smoke-tested trial requests a 153-minute provider TTL
SOLVER = Path(__file__).with_name("smoke_atlas_agent.py")


def matches_smoke(directory, bundle):
    with tarfile.open(bundle) as archive:
        members = {
            m.name.removeprefix("task/"): archive.extractfile(m).read()
            for m in archive
            if m.isfile() and m.name.startswith("task/")
        }
    return members == {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


async def attempt(task, key, parent, prefix, smoke, bundle, prepare_only):
    started = time.monotonic()
    destination = prefix / task.id
    with TemporaryDirectory(dir=parent) as tmp:
        work = Path(tmp)
        native = work / "task"
        write_native_task(task, native)
        data = tomllib.loads((native / "task.toml").read_text())
        if data["verifier"]["environment_mode"] != "shared" or data["verifier"]["restart_environment"]:
            raise ValueError(f"Task needs separate sandbox accounting: {key}")
        if (data["environment"]["cpus"], data["environment"]["memory_mb"]) != (1, 4096):
            raise ValueError(f"Unexpected solver allocation: {key}")
        if prepare_only:
            return {"task_id": task.id, "state": "materialized", "charged_seconds": 0}
        if key == "geopy__geopy-483" and matches_smoke(native, bundle):
            result = json.loads((smoke / "result.json").read_text())
            if result["task"] == key and result["exception"] is None and result["reward"] == {"reward": 1.0}:
                return {
                    "task_id": task.id,
                    "instance_id": key,
                    "state": "graded",
                    "reward": 1.0,
                    "charged_seconds": 0,
                    "reused_smoke": str(smoke),
                }
        if destination.exists():
            raise FileExistsError(f"Preserve the existing attempt for {task.id}")
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            str(SOLVER),
            "--native-directory",
            str(work),
            "--trial-name",
            "panel-attempt",
            "--task",
            key,
            "--destination",
            str(destination),
        )
        exit_code = await child.wait()
        lifecycle = work / "evidence/lifecycle.log"
        events = [json.loads(line) for line in lifecycle.read_text().splitlines()] if lifecycle.is_file() else []
        created = [e.get("sandbox_id") for e in events if e.get("event") == "created"]
        deleted = [e.get("sandbox_id") for e in events if e.get("event") == "deleted"]
        if exit_code or len(created) != 1 or not created[0] or created != deleted:
            return {
                "task_id": task.id,
                "instance_id": key,
                "state": "needs_reconciliation",
                "charged_seconds": MAX_SECONDS,
                "exit_code": exit_code,
            }
        result = json.loads((destination / "result.json").read_text())
        reward = (result["reward"] or {}).get("reward")
        return {
            "task_id": task.id,
            "instance_id": key,
            "state": "graded" if reward is not None else "ungraded",
            "agent_started": (destination / "agent-start.json").exists(),
            "reward": reward,
            "exception": result["exception"],
            "charged_seconds": time.monotonic() - started,
        }


async def run(args):
    source = StoragePath(args.inventory)
    (record,) = json.loads((source / "inventory.json").read_text())
    inventory = SampleInventory.model_validate(record)
    tasks, _ = panel_task_runtimes(inventory.qc_panel())
    panel = json.loads((source / "sample-ids.json").read_text())
    if [r["task_id"] for r in panel] != [task.id for task in tasks]:
        raise ValueError("Difficulty and quality panels differ")
    if not args.prepare_only and (len(tasks) != 100 or inventory.sample_seed != 0):
        raise ValueError("Expected 100 seeded, distinct tasks")
    prefix = StoragePath(args.output)
    if prefix.exists():
        raise FileExistsError(args.output)
    active = {}
    completed = []
    charged = 0.0
    position = 0
    stop = None
    with TemporaryDirectory() as parent:
        while True:
            concurrency = 4 if any(r["state"] == "graded" and not r.get("reused_smoke") for r in completed) else 1
            while (
                not stop
                and position < len(tasks)
                and len(active) < concurrency
                and (args.prepare_only or charged + (len(active) + 1) * MAX_SECONDS <= args.budget_seconds)
            ):
                task = tasks[position]
                key = panel[position]["instance_id"]
                future = asyncio.create_task(
                    attempt(task, key, parent, prefix, StoragePath(args.smoke), args.smoke_bundle, args.prepare_only)
                )
                active[future] = task.id
                position += 1
            if not active:
                break
            finished, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            for future in finished:
                task_id = active.pop(future)
                try:
                    item = future.result()
                except Exception as exc:
                    item = {
                        "task_id": task_id,
                        "state": "needs_reconciliation",
                        "error": type(exc).__name__,
                        "charged_seconds": MAX_SECONDS,
                    }
                completed.append(item)
                charged += item["charged_seconds"]
                if item["state"] == "needs_reconciliation":
                    stop = "sandbox or evidence requires reconciliation"
                if sum(r["state"] == "ungraded" for r in completed) >= 3:
                    stop = "three attempts ended without a grade"
            (prefix / "progress.json").write_text(json.dumps(completed))
    summary = {
        "panel_sha256": inventory.panel_sha256,
        "n": len(tasks),
        "completed": completed,
        "charged_seconds": charged,
        "budget_seconds": args.budget_seconds,
        "stop": stop or ("budget" if position < len(tasks) else "finished"),
    }
    (prefix / "summary.json").write_text(json.dumps(summary, indent=2))
    if summary["stop"] != "finished":
        raise RuntimeError(summary["stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--smoke-bundle", required=True, type=Path)
    parser.add_argument("--budget-seconds", required=True, type=int)
    parser.add_argument("--prepare-only", action="store_true")
    configure_coreweave_s3()
    asyncio.run(run(parser.parse_args()))
