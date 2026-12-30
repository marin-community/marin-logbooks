# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attach reviewed GLM descriptions to a fixed service desk release."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.harness.office.desk import DeskProvider, DeskSetup
from taskcompendium.models import TaskSpec

from experiments.post_training.festival.browser import desk_catalog, desk_digest

from .language import MODEL, REVISION


def descriptions(path: Path) -> dict[str, str]:
    """Read complete selected generations, retaining the exact teacher text."""
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (row["model"], row["revision"]) != (MODEL, REVISION) or row["name"] in result:
            raise ValueError(row["name"])
        result[row["name"]] = row["text"]
    return result


def guided(task: TaskSpec, texts: dict[str, str]) -> TaskSpec:
    """Keep the instructions, initial records, grader and tool schemas fixed."""
    env = task.environment_requirements
    (key,) = env.tool_providers
    requirement = env.tool_providers[key]
    setup = DeskSetup.model_validate(requirement.initial_state)
    if setup.descriptions is not None:
        raise ValueError("Input already includes descriptions")
    setup.descriptions = texts
    requirement = requirement.model_copy(update={"initial_state": setup.model_dump(mode="json", exclude_unset=True)})
    tools = DeskProvider().tools(requirement)
    if tuple(t.model_copy(update={"description": None}) for t in tools) != task.interaction_tools:
        raise ValueError("Desk tool schemas changed")
    env = env.model_copy(update={"tool_providers": {key: requirement}})
    return task.model_copy(update={"environment_requirements": env, "interaction_tools": tools})


def build(archive: Path, teacher: Path, output: Path):
    texts = descriptions(teacher)
    tasks = [guided(t, texts).model_dump_json() for t in desk_catalog(archive, desk_digest(archive)).values()]
    with output.open("xb") as stream:
        pq.write_table(pa.table({"task_spec": tasks}), stream, compression="zstd")
    print(len(tasks), "tasks", len(texts), "descriptions", sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.teacher, args.output)
