# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.reap.held_out import paired_interval, token_losses
from experiments.reap.vllm_plugin.reap_silence import silence


def test_a_loss_belongs_to_the_position_that_predicts_the_token():
    entries = [
        None,
        {"7": {"logprob": -1.0}},
        {"8": {"logprob": -2.0}, "3": {"logprob": -0.1}},
        {"9": {"logprob": -4.0}},
    ]
    assert token_losses([6, 7, 8, 9], [False, True, True, False], entries).tolist() == [2.0, 4.0]


def test_the_interval_is_paired_by_sequence():
    base = np.random.default_rng(1).normal(size=50) * 100
    assert paired_interval(base + 0.5, base) == pytest.approx((0.5, 0.5, 0.5))


def test_silencing_touches_only_the_named_layers():
    layers = [SimpleNamespace(mlp=SimpleNamespace(latent_up_proj=torch.nn.Linear(2, 2))) for _ in range(3)]
    silence(SimpleNamespace(model=SimpleNamespace(layers=layers)), [0, 2])
    assert [bool(layer.mlp.latent_up_proj.weight.any()) for layer in layers] == [False, True, False]
