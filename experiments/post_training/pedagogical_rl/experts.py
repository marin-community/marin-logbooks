# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""LoRA for stacked routed experts in the student model."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class ExpertProjection(nn.Module):
    """A separate pair of low-rank matrices per expert on top of a frozen projection."""

    def __init__(self, weight: nn.Parameter, rank: int):
        super().__init__()
        experts, outputs, inputs = weight.shape
        self.weight = weight.requires_grad_(False)
        self.left = nn.Parameter(torch.empty(experts, rank, inputs, device=weight.device))
        self.right = nn.Parameter(torch.zeros(experts, outputs, rank, device=weight.device))
        nn.init.uniform_(self.left, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))

    def forward(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        base = torch._grouped_mm(x, self.weight.transpose(1, 2), offs=offsets)
        low = torch._grouped_mm(x, self.left.to(x.dtype).transpose(1, 2), offs=offsets)
        return base + 2 * torch._grouped_mm(low, self.right.to(x.dtype).transpose(1, 2), offs=offsets)

    @torch.no_grad()
    def merged(self) -> torch.Tensor:
        return torch.baddbmm(self.weight.float(), self.right, self.left, alpha=2).to(self.weight.dtype)


class StudentExperts(nn.Module):
    def __init__(self, experts: nn.Module, rank: int):
        super().__init__()
        self.gate_proj = ExpertProjection(experts.gate_proj.weight, rank)
        self.up_proj = ExpertProjection(experts.up_proj.weight, rank)
        self.down_proj = ExpertProjection(experts.down_proj.weight, rank)

    def forward(self, routed_input: torch.Tensor, num_tokens_per_expert: torch.Tensor) -> torch.Tensor:
        offsets = num_tokens_per_expert.cumsum(dim=0, dtype=torch.int32)
        hidden = F.silu(self.gate_proj(routed_input, offsets)) * self.up_proj(routed_input, offsets)
        return self.down_proj(hidden, offsets)
