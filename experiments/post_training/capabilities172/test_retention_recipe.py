# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import launch, materialize


def test_retention_arms_keep_the_same_workload_and_only_change_the_intended_training_terms():
    preset = launch.training_preset(smoke=False, training_cluster=launch.P40.cluster)
    reference = materialize.ARMS["format"]
    original = launch.recipe(preset, False, reference).to_skyrl()
    examples = materialize._training_tasks(reference)
    for arm in ("formathalf", "formatkl"):
        treatment = materialize.ARMS[arm]
        assert materialize._training_tasks(treatment) == examples
        assert treatment.trainer_seed == reference.trainer_seed
        actual = launch.recipe(preset, False, treatment).to_skyrl()
        if arm == "formathalf":
            optimizer = actual["trainer"]["policy"]["optimizer_config"]
            optimizer["lr"] *= 2
        else:
            algorithm = actual["trainer"]["algorithm"]
            assert algorithm.pop("kl_loss_coef") == 0.04
            assert algorithm["use_kl_loss"]
            algorithm["use_kl_loss"] = False
        assert actual == original
