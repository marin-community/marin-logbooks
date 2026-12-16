# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply the timeout-only assignment list inside the pinned Harbor runtime."""

import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

import fsspec.config
from harbor.host_capabilities import host_capabilities_from_environment
from harbor.job import Job
from harbor_config import JobConfig
from marin.evaluation.harbor.trial_driver import (
    RuntimeOverlay,
    _model_authentication,
    _model_environment,
    _validate_job_tasks,
    effective_job_config,
)
from rigging.filesystem.s3_compat import s3_credential_options


async def run(request: dict) -> None:
    policy = JobConfig.model_validate(request["policy"], extra="forbid")
    overlay = RuntimeOverlay.model_validate(request["overlay"])
    config = effective_job_config(policy, overlay)
    assignments = request["assignments"]
    task_configs = await Job.resolve_task_configs(config)
    tasks = {task.path.name: task for task in task_configs if task.path is not None}
    if len(tasks) != 100 or len(assignments) != 102 or config.timeout_multiplier != 1.0:
        raise ValueError("Unexpected base cohort, planned timeout count or original time limit")
    subset = config.model_copy(
        update={
            "datasets": [],
            "tasks": [tasks[assignment["task"]] for assignment in assignments],
            "n_attempts": 1,
            "timeout_multiplier": request["timeout_multiplier"],
        }
    )
    capabilities = host_capabilities_from_environment(
        os.environ, model_authentication=_model_authentication(policy, overlay, host_environment=os.environ)
    )
    job = await Job.create(subset, host_capabilities=capabilities, guest_environment=_model_environment(subset))
    _validate_job_tasks(job)
    job._init_job_lock()
    assert job._job_lock is not None
    actual = Counter((trial.task.name, trial.task.digest) for trial in job._job_lock.trials)
    expected = Counter((assignment["task"], assignment["task_digest"]) for assignment in assignments)
    if actual != expected or any(trial.timeout_multiplier != 8.0 for trial in job._job_lock.trials):
        raise ValueError("The diagnostic did not resolve exactly the sealed timeout task digests at multiplier 8")
    await job.run()


if __name__ == "__main__":
    fsspec.config.conf.setdefault("s3", {}).update(s3_credential_options())
    asyncio.run(run(json.loads(Path(sys.argv[1]).read_text())))
