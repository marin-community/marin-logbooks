# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize a single fresh trial and validate it with Harbor. Never allocates a sandbox."""

import argparse
import json
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trial.config import TrialConfig
from inventory import HERE, OUT
from taskcompendium.harbor.native_package import write_native_task
from taskcompendium.models import TaskSpec


def prepare(parent, item, agent, repeat, *, spec_dir=OUT / "specs", suffix=""):
    key = item["instance_id"]
    name = f"p12757{suffix}-{key.rsplit('-', 1)[1]}-{agent}-{repeat}"
    directory = parent / name
    directory.mkdir(parents=True, exist_ok=False)
    package = directory / "task"
    spec = TaskSpec.model_validate_json((spec_dir / f"{key}.json").read_bytes())
    write_native_task(spec, package)
    loaded = Task(package)
    if loaded.config.environment.workdir != "/testbed":
        raise ValueError(f"Unexpected workspace for {key}")
    config = {
        "task": {"path": str(package.resolve())},
        "trials_dir": str((directory / "results").resolve()),
        "trial_name": name,
        "agent": {"name": agent},
        "environment": {"type": "daytona", "delete": True, "kwargs": {"provisioning": "declarative"}},
    }
    TrialConfig.model_validate_json(json.dumps(config), extra="forbid")
    path = directory / "trial.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("instance_id")
    parser.add_argument("agent", choices=["nop", "oracle"])
    parser.add_argument("repeat", type=int, choices=[1, 2])
    args = parser.parse_args()
    items = {x["instance_id"]: x for x in json.loads((HERE / "pilot.json").read_text())["sample"]}
    print(prepare(args.destination, items[args.instance_id], args.agent, args.repeat))
