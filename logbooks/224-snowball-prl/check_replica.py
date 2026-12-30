# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Verify base sharing and adapter separation for second-phase reachability."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from skyrl_train.models.grug_moe import GrugMoeConfig, GrugMoeForCausalLM

from experiments.post_training.pedagogical_rl.policy import (
    frozen_student,
    load_policy,
    restore_adapters,
    student_replica,
)


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(224)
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
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        GrugMoeForCausalLM(config).save_pretrained(root)
        teacher = load_policy(root, ["cpu"], 16)
        student = student_replica(teacher, ["cpu"], 64)
        tq = teacher.model.layers[0].self_attn.q_proj
        sq = student.model.layers[0].self_attn.q_proj
        assert tq.weight.data_ptr() == sq.weight.data_ptr()
        assert (
            teacher.model.layers[0].mlp.experts.up_proj.weight.data_ptr()
            == student.model.layers[0].mlp.experts.up_proj.weight.data_ptr()
        )
        x = torch.randn(8, 64, dtype=torch.bfloat16)
        expected = tq(x)
        params = {k: torch.randn_like(p) * 0.1 for k, p in student.named_parameters() if p.requires_grad}
        path = root / "test.safetensors"
        save_file(params, str(path))
        restore_adapters(student, str(path), root / "copy.safetensors")
        with frozen_student(teacher, student) as scorer:
            actual = scorer.model.layers[0].self_attn.q_proj(x)
            assert not actual.requires_grad
            assert not torch.equal(actual, expected)
        torch.testing.assert_close(tq(x), expected)
        assert tq(x).requires_grad


if __name__ == "__main__":
    main()
