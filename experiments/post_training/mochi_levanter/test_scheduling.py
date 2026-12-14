# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from skyrlrecipe import RLEntrypoint

from experiments.post_training.mochi_levanter import rollout_selection
from experiments.post_training.mochi_levanter.replay_online import OnlineBatch, ReplayRow
from experiments.post_training.mochi_levanter.rollout_selection import scratch_prefix
from experiments.post_training.mochi_levanter.scheduling import MIXED, SINGLE, scheduling_preset
from experiments.post_training.mochi_levanter.scheduling_metrics import response_statistics
from experiments.post_training.rl_presets import Training


@pytest.mark.parametrize("racks,mixed", [(3, False), (3, True), (10, True)])
@pytest.mark.parametrize("age,top_k", [(8, 0), (16, 8), (32, 8)])
def test_rolling_settings(racks, mixed, age, top_k):
    p = scheduling_preset(
        racks=racks, updates=32, refill="completion", age=age, top_k=top_k, mixed=mixed, screen=False, machine_slots=224
    )
    assert isinstance(p.recipe.layout.workload, Training)
    plan = p.recipe.layout.workload.plan
    assert plan.entrypoint == RLEntrypoint.LEVANTER_TRAIN.value
    assert (plan.policy_num_nodes, plan.policy_num_gpus_per_node) == (16, 4)
    assert plan.num_inference_engines == (racks - 1) * 4
    assert plan.inference_engine_data_parallel_size == plan.inference_engine_expert_parallel_size == 16
    size = {3: 32, 10: 128}[racks]
    assert plan.train_batch_size == plan.policy_mini_batch_size == size
    assert plan.n_samples_per_prompt == 8 and p.seed == 20261020
    if mixed:
        assert p.tasks == "big-mochi@2026.12.14.14583276"
    assert p.batch_mix is not None
    quotas = p.batch_mix.groups(size, set(SINGLE) | ({"calibforge"} if mixed else set()))
    assert quotas == {k: v * (size // 32) for k, v in (MIXED if mixed else SINGLE).items()}
    assert "goedel" not in quotas and sum(quotas.values()) == size
    assert p.evaluations[0].at_start and p.evaluations[0].every == 16
    c = p.recipe.config
    assert c.trainer.model_load_retry.max_retries == 2
    sessions = c.environment.task_sessions
    assert sessions["factory_order"][:2] == ("shellsim", "daytona")
    assert sessions["daytona"]["api_key_env"] == "DAYTONA_RL_API_KEY"
    b = c.trainer.rollout_buffer
    assert (b.refill, b.dispatch_batches, b.max_in_flight, b.batch_policy, b.max_staleness_steps) == (
        "completion",
        8,
        4 * size,
        "rolling",
        age,
    )
    assert c.generator.sampling_params.logprobs == top_k
    assert c.generator.expert_block_sync.verify
    assert c.generator.speculative_decoding is None
    assert c.generator.engine_init_kwargs["compilation_config"]["mode"] == 3
    assert c.generator.engine_init_kwargs["enable_return_routed_experts"]
    assert c.trainer.policy.megatron_config.moe_router_replay


def test_largest_remainder_after_removing_goedel():
    for original, wanted in [
        ([5, 5, 7, 5, 4], SINGLE),
        ([6, 4, 4, 6, 4, 3], MIXED),
    ]:
        floors, remainders = zip(*(divmod(32 * x, sum(original)) for x in original), strict=True)
        extra = sorted(range(len(original)), key=lambda i: -remainders[i])[: 32 - sum(floors)]
        assert [x + (i in extra) for i, x in enumerate(floors)] == list(wanted.values())


def test_screen_preserves_startup_settings():
    p = scheduling_preset(
        racks=3, updates=16, refill="group", age=8, top_k=0, mixed=False, screen=True, machine_slots=224
    )
    assert p.recipe.config.trainer.model_load_retry.max_retries == 0
    assert not p.evaluations


def test_response_statistics():
    row = ReplayRow(
        tokens=np.arange(5),
        loss_mask=np.array([1, 0, 1, 1]),
        advantages=np.array([1, -1, 0, 0.5]),
        rollout_logprobs=np.array([-3.0, -8.0, -1.0, -1.0]),
    )
    batch = OnlineBatch((row,), (np.array([9, 10, 1, 1]),), 3)
    (out,) = response_statistics(batch, np.array([-1.0, -2.0, -1.0]), ("uid",))
    assert out["bins"] == {9: [1, 1, 0, 2, 2, 1], 1: [2, 0, 0, -1, 1, 1]}


def test_disposable_prefix_needs_bucket_root_and_suffix(monkeypatch):
    for prefix in ("s3://marin-us-east-08a/marin/tmp/ttl=7d/job", "s3://marin-us-east-08a/tmp/ttl=7d/"):
        monkeypatch.setenv("MARIN_PREFIX", prefix)
        with pytest.raises(ValueError, match="bucket-root"):
            scratch_prefix()
    valid = "s3://marin-us-east-08a/tmp/ttl=7d/example"
    monkeypatch.setenv("MARIN_PREFIX", valid)
    assert scratch_prefix() == valid


def test_mixed_selection_reads_the_full_lock(monkeypatch):
    monkeypatch.delenv("MARIN_PREFIX", raising=False)
    monkeypatch.setattr(rollout_selection, "content_sha256", lambda path: rollout_selection.MIXED[2])
    source = rollout_selection.selection(mixed=True)
    assert source.version == rollout_selection.MIXED[1]
    assert source.path() == f"s3://marin-us-east-02a/marin/{rollout_selection.MIXED[0]}/{rollout_selection.MIXED[1]}"
    monkeypatch.setattr(rollout_selection, "content_sha256", lambda path: "different")
    with pytest.raises(ValueError, match="six-family lock"):
        rollout_selection.selection(mixed=True)
