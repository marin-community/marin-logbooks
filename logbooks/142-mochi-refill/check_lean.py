# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check one real Big Mochi verifier from a rendered launch. No training or model requests."""

import argparse
import asyncio
import time
from pathlib import Path

import pyarrow.parquet as pq
from cloud.iris.launch_config import load_launch_config
from marinskyrl.runtime_options import shellbox_configs
from omegaconf import OmegaConf
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from shellbox.requirements import machine_spec
from skyrl_train.dataset.tasks import _verifier_machine_settings
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec, grader_environment
from taskcompendium.runtime.task_grading import sandbox_grade


def first_proof(source):
    with (StoragePath(source.uri) / source.relative_path).open("rb") as handle:
        for batch in pq.ParquetFile(handle).iter_batches(columns=["family", "task_spec"], batch_size=64):
            for row in batch.to_pylist():
                if row["family"] == "goedel":
                    return TaskSpec.model_validate_json(row["task_spec"])
    raise ValueError("Missing Goedel row")


async def check(path: Path):
    config = load_launch_config(path)
    task = first_proof(config.inputs.train_data[0])
    assert task.source.dataset == "PrincetonPLI/Goedel-Prover-V3-train"
    environment = grader_environment(task.grader)
    assert environment is not None
    settings = OmegaConf.to_container(config.skyrl.environment.task_sessions, resolve=True)
    deployment, _ = shellbox_configs(settings)
    assert deployment.credentials() == ("DAYTONA_RL_API_KEY",)
    options = settings["task_spec"]
    runtime = _verifier_machine_settings(options, task)
    request = machine_spec(environment, runtime)
    limit = options["session"]["verifier_timeout"]
    print("Verifier", type(request.source).__name__, runtime.cpus, runtime.memory_mb, runtime.storage_mb, limit, flush=True)
    started = time.monotonic()
    async with deployment.context() as machines:
        async with asyncio.timeout(limit):
            result = await sandbox_grade(task, None, machines, request, timeout=limit)
    print(result.status, result.reward, result.failure, round(time.monotonic() - started, 2), flush=True)
    if result.status not in (Outcome.GRADED, Outcome.SUBMISSION_FAILURE) or result.reward != 0:
        raise RuntimeError(f"Expected a graded negative control, got {result.status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    configure_coreweave_s3()
    asyncio.run(check(parser.parse_args().config))
