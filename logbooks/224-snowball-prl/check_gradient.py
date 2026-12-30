# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU parity check in the locked SkyRL environment."""

import math

import torch
from skyrl_train.models.grug_moe import GrugMoeConfig, GrugMoeForCausalLM

from experiments.post_training.pedagogical_rl.adapters import add_adapters, merged_projections
from experiments.post_training.pedagogical_rl.objective import (
    completion_logprobs,
    group_advantages,
    imitation_loss,
    jump_score,
    teacher_loss,
)


def main() -> None:
    torch.manual_seed(4)
    torch.set_num_threads(1)
    config = GrugMoeConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_local_experts=8,
        num_hidden_layers=4,
        num_experts_per_tok=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        sliding_window=16,
    )
    model = GrugMoeForCausalLM(config)
    original = GrugMoeForCausalLM(config)
    original.load_state_dict(model.state_dict())
    add_adapters(model, rank=16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    prompt, response = [1, 2, 3], [4, 5, 6, 7]
    ids = torch.tensor([prompt + response])
    reference = original(input_ids=ids).logits.log_softmax(dim=-1)[0]
    expected = reference[torch.arange(2, 6), response]
    logp = completion_logprobs(model, prompt, response)
    torch.testing.assert_close(logp, expected)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    good, bad = group_advantages([0.8, 0.2])
    assert math.isclose(good, 0.3) and math.isclose(bad, -0.3)
    teacher_loss(logp, good).backward()
    optimizer.step()
    updated = completion_logprobs(model, prompt, response)
    assert updated.sum() > logp.sum()
    projections = merged_projections(model)
    assert len(projections) == 7 * config.num_hidden_layers
    original.load_state_dict(projections, strict=False)
    torch.testing.assert_close(completion_logprobs(original, prompt, response), updated)
    updated_reference = original(input_ids=ids).logits.log_softmax(dim=-1)[0, 2:6]
    gaps = updated_reference.amax(dim=-1) - updated_reference[torch.arange(4), response]
    target = torch.exp(1.5 * gaps).mean().pow(-1 / 1.5).item()
    assert math.isclose(jump_score(original, prompt, response, 1.5), target, rel_tol=1e-6)
    lp = torch.tensor([-1.0, -1.0 - math.log(3)], requires_grad=True)
    loss = imitation_loss(lp, slope=1, threshold=-1)
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.tensor([-2 / 3, -1 / 3]))
    print("PASS: completion alignment, policy update, merged logits, detached student gradient")


if __name__ == "__main__":
    main()
