# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Apply LoRA to Snowball's attention and shared expert projections."""

import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora import Linear
from torch import nn

PROJECTIONS = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|shared_expert\.(gate|up|down)_proj)"


def add_adapters(model: nn.Module, rank: int, dropout: float = 0.0) -> None:
    """Keep the original forward path for the frozen student used to compute reachability."""
    model.requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=dropout, target_modules=PROJECTIONS, bias="none")
    inject_adapter_in_model(config, model)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()


@torch.no_grad()
def merged_projections(model: nn.Module) -> dict[str, torch.Tensor]:
    """Send only updated weights in the checkpoint layout accepted by the serving model."""
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, Linear):
            base = module.get_base_layer().weight
            merged = base.float() + module.get_delta_weight("default")
            result[f"{name}.weight"] = merged.to(dtype=base.dtype, device="cpu")
    if not result:
        raise ValueError("No LoRA projections to export")
    return result
