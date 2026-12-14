# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Phase 2 transport-aware seal against archived Harbor outcomes."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from marin.evaluation.harbor.driver_config import HarborErrorTaxonomy
from rigging.filesystem.storage_path import StoragePath


@pytest.mark.parametrize("transport_failure", [True, False])
def test_phase2_seal_requires_ninety_percent_usable_attempts(tmp_path, monkeypatch, transport_failure):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    phase2_scores = importlib.import_module("phase2_scores")
    job = tmp_path / "results/harbor_jobs/job"
    job.mkdir(parents=True)
    lock = {"trials": [{"task": {"name": "task", "digest": "test-digest"}}] * 8}
    (job / "lock.json").write_text(json.dumps(lock))
    for i in range(8):
        name = f"attempt-{i}"
        path = job / name
        path.mkdir()
        row = {
            "finished_at": "2026-12-14T20:00:00Z",
            "config": {"task": {"path": "cohort/task"}},
            "trial_name": name,
            "agent_info": {"name": "mini-swe-agent", "version": "2.1.0"},
            "verifier_result": {"rewards": {"reward": 1.0 if i == 0 else 0.0}},
        }
        if i == 1:
            row["exception_info"] = {
                "exception_type": "NonZeroAgentExitCodeError",
                "exception_message": "HTTPStatusError: Server error '502 Bad Gateway'" if transport_failure
                else "Agent exited after rejecting an invalid action.",
            }
        if i == 2:
            row["exception_info"] = {"exception_type": "AgentTimeoutError"}
            row["verifier_result"] = None
        (path / "result.json").write_text(json.dumps(row))
    taxonomy = HarborErrorTaxonomy(
        infrastructure=frozenset({"APIConnectionError"}),
        agent=frozenset({"AgentTimeoutError", "NonZeroAgentExitCodeError"}),
        passthrough=frozenset(),
        undecided=frozenset(),
    )
    executor = SimpleNamespace(config=SimpleNamespace(error_taxonomy=taxonomy), resume_identity=None)
    evaluation = SimpleNamespace(executor=executor, identity=SimpleNamespace(output_dir=str(tmp_path / "results")))
    monkeypatch.setattr(phase2_scores, "launch_spec", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(phase2_scores, "prepare_evaluation_batch", lambda _: SimpleNamespace(evaluations=[evaluation]))
    monkeypatch.setattr(phase2_scores, "validate_harbor_resume_root", lambda *_: None)
    monkeypatch.setattr(phase2_scores, "harbor_runtime_descriptor", lambda: "test-runtime")
    result = phase2_scores.seal(StoragePath(str(tmp_path)), "sft", {"task": "test-digest"})
    path = tmp_path / phase2_scores.V4_EVALS / "seals/sft.json"
    if transport_failure:
        assert result is None
        assert not path.exists()
    else:
        assert json.loads(path.read_text())["scored"] == 8
        assert result["agent_limit_zeros"]["AgentTimeoutError"] == 1
