# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run one hosted Atlas coding-agent attempt on a frozen native Harbor package."""
import asyncio
import hashlib
import json
import logging
import os
import tarfile
import time
from dataclasses import replace
from pathlib import Path

from finestore.rl.difficulty import Solver
from harbor.models.trial.config import TrialConfig
from harbor.trial.hooks import TrialEvent
from harbor.trial.trial import Trial
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy
from rigging.secrets import require_secret
from taskcompendium.request_budget import RequestBudget

from experiments.post_training.glm import resolve_glm_base_url
from experiments.post_training.task_curation.difficulty_protocol import GLM_RELAY_JOB, PINS
from experiments.post_training.task_curation.difficulty_provider import ProviderLimits
from experiments.post_training.task_curation.difficulty_relay import budget_relay
from experiments.post_training.task_curation.difficulty_sampling import request_parameters, sampling_settings
from experiments.post_training.task_curation.difficulty_trials import worker_host_capabilities

DEST = os.environ["SUPPLEMENT_OUTPUT_ROOT"].rstrip("/") + "/agent-smoke"
ROOT = Path("/tmp/issue-12757-geopy")
TASK = "geopy__geopy-483"


def receipt(name, data):
    (StoragePath(DEST) / name).write_text(json.dumps(data, indent=2))


async def solve(url, settings, caps, paths):
    trial_url = url + "/geopy-smoke/v1"
    config = TrialConfig.model_validate(
        {
            "task": {"path": str(ROOT / "task")},
            "trial_name": "geopy-smoke",
            "trials_dir": str(ROOT / "trials"),
            "trial_attempt_timeout_sec": 9000,
            "environment": {
                "type": "daytona",
                "delete": True,
                "kwargs": {"provisioning": "declarative", "ttl_minutes": 153},
            },
            "agent": {
                "name": "terminus-2",
                "model_name": "openai/glm-5.3",
                "kwargs": {
                    "api_base": trial_url,
                    "max_turns": 50,
                    "temperature": settings.temperature,
                    "proactive_summarization_threshold": settings.context_tokens - settings.input_tokens,
                    "model_info": {
                        "max_input_tokens": settings.context_tokens,
                        "max_output_tokens": settings.output_tokens,
                        "input_cost_per_token": 0.0,
                        "output_cost_per_token": 0.0,
                    },
                    "llm_call_kwargs": request_parameters(settings),
                },
            },
        }
    )

    trial = await Trial.create(config, host_capabilities=replace(caps, model_authentication={trial_url: "EMPTY"}))

    async def started(event):
        receipt("agent-start.json", {"task": TASK, "started_at": event.timestamp.isoformat()})

    async def capture(event):
        diff = await trial.agent_environment.exec(
            command="git -C /testbed status --porcelain --untracked-files=normal && git -C /testbed diff --stat HEAD",
            timeout_sec=15,
        )
        (paths / "workspace-status.txt").write_text(diff.stdout or "")

    trial.add_hook(TrialEvent.AGENT_START, started)
    trial.add_hook(TrialEvent.VERIFICATION_START, capture)
    result = await trial.run()
    return result


def main():
    configure_coreweave_s3()
    ROOT.mkdir(exist_ok=False)
    paths = ROOT / "evidence"
    paths.mkdir()
    started = time.time()
    receipt("coordinator-start.json", {"task": TASK, "time": started})
    bundle = Path(os.environ["GEOPY_BUNDLE"])
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == os.environ["GEOPY_SHA256"]
    with tarfile.open(bundle) as t:
        t.extractall(ROOT, filter="data")
    s = sampling_settings(Solver.HOSTED, [])
    caps = worker_host_capabilities(
        {}, {"DAYTONA_DATA_API_KEY": require_secret("DAYTONA_DATA_API_KEY"), "DAYTONA_TARGET": "us"}
    )
    endpoint = resolve_glm_base_url(GLM_RELAY_JOB)
    logger = logging.getLogger("shellbox.backends.daytona.lifecycle")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler(paths / "lifecycle.log"))
    try:
        with budget_relay(
            endpoint=endpoint,
            model="glm-5.3",
            api_key=require_secret("GLM_BULK_TOKEN"),
            tokenizer_model="zai-org/GLM-5.3",
            tokenizer_revision=PINS[Solver.HOSTED].revision,
            parameters=request_parameters(s),
            budget=RequestBudget(s.context_tokens, s.input_tokens, s.output_tokens),
            provider_limits=ProviderLimits(1, 2, 300),
            receipts=paths / "model-requests",
        ) as url:
            result = asyncio.run(solve(url, s, caps, paths))
        receipt(
            "result.json",
            {
                "task": TASK,
                "agent": "terminus-2",
                "model": "glm-5.3",
                "wall_seconds": time.time() - started,
                "reward": result.verifier_result.rewards if result.verifier_result else None,
                "exception": result.exception_info.exception_type if result.exception_info else None,
            },
        )
    finally:
        for name in [
            "agent/trajectory.json",
            "verifier/report.json",
            "verifier/test_results.json",
            "verifier/test_output.log",
        ]:
            path = ROOT / "trials" / "geopy-smoke" / name
            if path.is_file():
                copy(str(path), DEST + "/" + name)
        archive = ROOT / "evidence.tar.gz"
        with tarfile.open(archive, "w:gz") as t:
            t.add(paths, arcname="evidence")
        copy(str(archive), DEST + "/evidence.tar.gz")


if __name__ == "__main__":
    main()
