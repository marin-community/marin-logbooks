# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Qualify declarative provisioning on one frozen BFCL environment without a model."""

import asyncio
import json
import tempfile
from pathlib import Path

import yaml
from freeze_cohorts import freeze
from harbor.environments.factory import EnvironmentFactory
from harbor.host_capabilities import HostCapabilities
from harbor.job import Job
from harbor.models.trial.paths import TrialPaths
from harbor.trial.trial import load_task
from harbor_config import JobConfig
from marin.evaluation.harbor.trial_driver import effective_job_config
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DaytonaConnection

ROOT = Path(__file__).parent
MARKER = "sftscale134-declarative-ok"


async def qualify() -> None:
    await freeze(True)
    config = effective_job_config(JobConfig.model_validate(yaml.safe_load((ROOT / "harbor/bfcl.yaml").read_text())))
    assert config.environment.kwargs["image_build"] == "declarative"
    first = json.loads((ROOT / "cohorts.json").read_text())["bfcl"][0]
    tasks = await Job.resolve_task_configs(config)
    selected = next(task for task in tasks if task.get_task_id().get_name() == first)
    task = await load_task(
        selected, disable_verification=config.verifier.disable or config.verifier.import_path is not None
    )
    capabilities = HostCapabilities(daytona=DaytonaConnection(api_key=require_secret("DAYTONA_EVAL_API_KEY")))
    with tempfile.TemporaryDirectory(prefix="sftscale134-daytona-probe-") as directory:
        environment = EnvironmentFactory.create_environment_from_config(
            config=config.environment,
            environment_dir=task.paths.environment_dir,
            environment_name=task.short_name,
            session_id="sftscale134-declarative",
            trial_paths=TrialPaths(Path(directory) / "trial"),
            task_env_config=task.config.environment,
            host_capabilities=capabilities,
            guest_environment={},
        )
        resources = environment.task_env_config
        assert resources.cpus is None or 0 < resources.cpus <= 4
        assert resources.memory_mb is None or 0 < resources.memory_mb <= 8192
        assert resources.storage_mb is None or 0 < resources.storage_mb <= 10240
        assert resources.gpus in (None, 0)
        async with asyncio.TaskGroup() as service_tasks:
            try:
                await environment.start(False, service_tasks=service_tasks)
                result = await environment.exec(f"printf {MARKER}")
                assert result.return_code == 0 and result.stdout == MARKER
            finally:
                await environment.stop(True)
    print(json.dumps({"task": first, "image_build": "declarative", "command_exit": result.return_code, "closed": True}))


if __name__ == "__main__":
    asyncio.run(qualify())
