"""Sizing must exercise structural gradients and non-sentinel replay inputs."""

import torch

from skyrl_train.config.ftpo import FTPOConfig
from skyrl_train.ftpo import FTPOInputs, ftpo_counts, ftpo_loss
from skyrl_train.models.megatron_router_replay import dense_replay_targets, validate_replay_geometry
from skyrl_train.trainer_memory_profile import sizing_ftpo_targets, sizing_replay_routes


def test_sizing_targets_drive_boundary_gradients_and_disjoint_repair_span():
    sampled = torch.tensor([[7, 8, 9, 10], [2, 3, 4, 5]])
    targets = sizing_ftpo_targets(sampled, 64)
    counts = ftpo_counts([targets], [torch.ones_like(sampled)], lambda value: value)
    logits = torch.zeros((2, 64), requires_grad=True)
    losses, _ = ftpo_loss(FTPOInputs(logits, targets, sampled[:, 0], counts), FTPOConfig(repair_sft_weight=1))
    losses.sum().backward()
    assert counts.examples == 2 and counts.repair_tokens == 6
    assert (logits.grad.gather(1, sampled[:, :1]) > 0).all()
    assert (logits.grad.gather(1, targets.candidate_ids[:, 0, :20]) < 0).all()
    assert (losses[:, 1:] == 0).all()


def test_sizing_replay_hits_every_prediction_position_with_balanced_load():
    routes = sizing_replay_routes(batch_size=1, response_tokens=32, layers=3, topk=4, experts=16, device=torch.device('cpu'))
    validate_replay_geometry(num_layers_captured=3, expected_moe_layers=3, topk_captured=4, expected_topk=4,
                             num_experts=16, targets=routes, response_len=32, num_actions=32)
    _, mask = dense_replay_targets(routes, 1, 40, 32)
    assert mask.sum() == 32
    for layer in range(3):
        load = routes[0, :, layer].flatten().bincount(minlength=16)
        assert load.max() == load.min()
