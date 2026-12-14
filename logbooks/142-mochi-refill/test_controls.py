# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .controls import audit, compare


def fixture(root, attempt, refill):
    """Write enough of the native JSON receipt to check scientific notation and frozen settings."""
    path = root / attempt
    (path / "trace").mkdir(parents=True)
    optimizer = dict(
        scheduler="constant_with_warmup",
        optimizer="MuonH",
        lr=1e-5,
        max_grad_norm=0,
        num_warmup_steps=0,
        weight_decay=0,
        adam_betas=[0.9, 0.95],
        optimizer_kwargs=dict(
            adam_lr=2.307692307692308e-6,
            epsilon=1e-8,
            muon_epsilon=1e-8,
            momentum=0.95,
            nesterov=True,
            backend_steps=5,
            offload_momentum=True,
            expert_normalization="all_experts",
        ),
    )
    recipe = dict(
        trainer=dict(
            algorithm=dict(
                off_policy_correction="tis",
                eps_clip_high=0.2,
                eps_clip_low=0.2,
                loss_reduction="token_mean",
                advantage_estimator="rloo_n",
            ),
            policy=dict(optimizer_config=optimizer),
            max_steps=1,
            rollout_buffer=dict(refill=refill, max_staleness_steps=8, dispatch_batches=8),
        ),
        generator=dict(
            speculative_decoding=None,
            sampling_params=dict(temperature=0.7, top_p=1, logprobs=0),
            engine_init_kwargs=dict(compilation_config=dict(mode=3), enable_return_routed_experts=True),
        ),
    )
    config = dict(run=dict(attempt_id=attempt, seed=20261020), skyrl=recipe, inputs={})
    (path / "resolved.yaml").write_text(json.dumps(dict(config=config)))
    metrics = {
        "async/rejected_count/missing_behavior_topk": 0,
        "policy/step": 1,
        "trainer/global_step": 1,
        "policy/policy_lr": 1e-5,
        "policy/adam_lr": optimizer["optimizer_kwargs"]["adam_lr"],
        "policy/router_replay/hit_fraction": 1.0,
        "policy/policy_update_steps": 1,
        "policy/dropped": 0,
        "policy/skipped_steps": 0,
        "policy/trained_tokens": 16,
        "async/performance/consumed_loss_tokens": 16,
        "policy/replayed_tokens": 20,
        "policy/correction/truncated_fraction": 0.125,
        "policy/ppo_clip_ratio": 0.0,
    }
    (path / "trace" / "metrics-train-1.json").write_text(json.dumps(dict(metrics=metrics)))
    return path


def test_effective_rates_and_dispatch_contract(tmp_path):
    a = fixture(tmp_path, "a", "group")
    b = fixture(tmp_path, "b", "completion")
    summary = compare([a, b])
    assert summary["common"]["optimizer"]["epsilon"] == 1e-8
    assert summary["arms"][0]["totals"] == dict(replayed=20, loss_tokens=16, correction_truncated=2, clipped=0)
    file = b / "resolved.yaml"
    doc = json.loads(file.read_bytes())
    doc["config"]["skyrl"]["trainer"]["rollout_buffer"]["dispatch_batches"] = 12
    file.write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        compare([a, b])
    metrics = a / "trace" / "metrics-train-1.json"
    doc = json.loads(metrics.read_bytes())
    doc["metrics"]["policy/policy_lr"] *= 2
    metrics.write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        audit(a)


def test_reports_missing_candidates_separately(tmp_path):
    a = fixture(tmp_path, "a", "completion")
    launch = a / "resolved.yaml"
    doc = json.loads(launch.read_bytes())
    doc["config"]["skyrl"]["generator"]["sampling_params"]["logprobs"] = 8
    launch.write_text(json.dumps(doc))
    metrics = a / "trace" / "metrics-train-1.json"
    doc = json.loads(metrics.read_bytes())
    doc["metrics"]["async/rejected_count/missing_behavior_topk"] = 3
    metrics.write_text(json.dumps(doc))
    _, report = audit(a)
    assert report["condition"]["top_k"] == 8
    assert report["rejected_missing_behavior_topk"] == 3
