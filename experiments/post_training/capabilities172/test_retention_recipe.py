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
