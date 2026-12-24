# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from experiments.post_training.capabilities172 import launch, materialize
from experiments.post_training.rl_presets import Training


def test_retention_arms_keep_the_same_workload_and_only_change_the_intended_training_terms():
    reference = materialize.ARMS["format"]
    preset = launch.training_preset(False, launch.P40.cluster, reference)
    assert isinstance(preset.recipe.layout.workload, Training)
    original_plan = preset.recipe.layout.workload.plan
    original = launch.recipe(preset, False, reference).to_skyrl()
    examples = materialize._training_tasks(reference)
    for arm in ("formathalf", "formatkl"):
        treatment = materialize.ARMS[arm]
        assert materialize._training_tasks(treatment) == examples
        assert treatment.trainer_seed == reference.trainer_seed
        variant = launch.training_preset(False, launch.P40.cluster, treatment)
        plan = variant.recipe.layout.workload.plan
        actual = launch.recipe(variant, False, treatment).to_skyrl()
        if arm == "formathalf":
            assert plan == original_plan
            optimizer = actual["trainer"]["policy"]["optimizer_config"]
            optimizer["lr"] *= 2
        else:
            assert plan == replace(original_plan, reference_num_nodes=2)
            assert not plan.colocate_policy_ref and plan.num_nodes == 7
            algorithm = actual["trainer"]["algorithm"]
            assert algorithm.pop("kl_loss_coef") == 0.04
            assert algorithm["use_kl_loss"]
            algorithm["use_kl_loss"] = False
        assert actual == original


def test_rate_replication_matches_the_second_training_stream_and_only_changes_step_size():
    full = materialize.ARMS["formatrep"]
    half = materialize.ARMS["formathalfrep"]
    assert materialize._training_tasks(half) == materialize._training_tasks(full)
    reference = launch.training_preset(False, launch.P40.cluster, full)
    candidate = launch.training_preset(False, launch.RENO_CLUSTER, half)
    assert reference.seed == candidate.seed
    control = launch.recipe(reference, False, full).to_skyrl()
    actual = launch.recipe(candidate, False, half).to_skyrl()
    actual["trainer"]["policy"]["optimizer_config"]["lr"] *= 2
    assert actual == control


def test_smaller_layout_preserves_rollout_and_training_batches_while_moving_adam_state():
    for arm in ("format", "formathalf", "recall", "restated", "review", "guided"):
        control = materialize.ARMS[arm]
        reduced = materialize.ARMS[f"{arm}24"]
        standard = launch.training_preset(False, launch.P40.cluster, control)
        smaller = launch.training_preset(False, launch.P40.cluster, reduced)
        assert isinstance(standard.recipe.layout.workload, Training)
        plan = smaller.recipe.layout.workload.plan
        assert plan == replace(standard.recipe.layout.workload.plan, policy_num_nodes=2)
        assert plan.num_nodes == 3
        original = launch.recipe(standard, False, control).to_skyrl()
        candidate = launch.recipe(smaller, False, reduced).to_skyrl()
        optimizer = candidate["trainer"]["policy"]["megatron_config"].pop("optimizer_config_kwargs")
        assert optimizer["optimizer_cpu_offload"] and optimizer["optimizer_offload_fraction"] == 1
        assert candidate == original
        assert smaller.seed == standard.seed
        assert materialize._training_tasks(reduced) == materialize._training_tasks(control)
