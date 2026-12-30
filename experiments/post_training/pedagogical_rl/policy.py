# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-host Snowball LoRA learner using MarinSkyRL's Grug model."""

from contextlib import contextmanager
from pathlib import Path

import torch
from accelerate import load_checkpoint_and_dispatch
from peft.tuners.lora import Linear
from skyrl_train.models.grug_moe import (
    GrugMoeAttention,
    GrugMoeConfig,
    GrugMoeForCausalLM,
    enable_grug_grouped_mm,
)
from torch.nn.attention.varlen import varlen_attn

from experiments.post_training.pedagogical_rl.adapters import add_adapters


class UnpaddedAttention(GrugMoeAttention):
    """Use PyTorch FlashAttention for a single unpadded trajectory with Snowball's local windows."""

    def _eager_attention(self, query, key, value, attention_mask, *, is_long):
        assert attention_mask is None and query.shape[0] == 1
        length = query.shape[1]
        bounds = torch.tensor([0, length], dtype=torch.int32, device=query.device)
        key = self._repeat_kv_heads(key)
        value = self._repeat_kv_heads(value)
        output = varlen_attn(
            query[0],
            key[0],
            value[0],
            bounds,
            bounds,
            length,
            length,
            window_size=(-1 if is_long else self.config.sliding_window - 1, 0),
        )
        return output.unsqueeze(0), value


def load_policy(path: Path, devices: list[int], rank: int, dropout: float = 0.0) -> GrugMoeForCausalLM:
    """Shard complete decoder layers over the learner GPUs. Frozen router offsets stay in fp32."""
    config = GrugMoeConfig.from_pretrained(path)
    with torch.device("meta"):
        model = GrugMoeForCausalLM(config)
        for layer in model.model.layers:
            layer.self_attn = UnpaddedAttention(config)
    placement = {
        "model.embed_tokens": devices[0],
        "model.embed_norm": devices[0],
        "model.embed_gated_norm": devices[0],
        "model.norm": devices[-1],
        "model.final_gated_norm": devices[-1],
        "lm_head": devices[-1],
    }
    for index in range(config.num_hidden_layers):
        placement[f"model.layers.{index}"] = devices[index * len(devices) // config.num_hidden_layers]
    model.bfloat16()
    for layer in model.model.layers:
        layer.mlp.router.bias = layer.mlp.router.bias.float()
    load_checkpoint_and_dispatch(
        model,
        str(path),
        device_map=placement,
        strict=True,
        no_split_module_classes=["GrugMoeDecoderLayer"],
    )
    enable_grug_grouped_mm(model)
    add_adapters(model, rank, dropout)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


@contextmanager
def frozen_student(model: GrugMoeForCausalLM):
    """Temporarily remove all teacher deltas to score against the original policy."""
    adapters = [m for m in model.modules() if isinstance(m, Linear)]
    model.eval()
    try:
        for adapter in adapters:
            adapter.enable_adapters(False)
        with torch.no_grad():
            yield
    finally:
        for adapter in adapters:
            adapter.enable_adapters(True)
        model.train()
