# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-update policy gradient and student imitation objectives for PRL."""

import math
from collections.abc import Sequence
from statistics import fmean

import torch
import torch.nn.functional as F
from skyrl_train.models.grug_moe import GrugMoeForCausalLM
from torch import nn
from torch.utils.checkpoint import checkpoint

VOCAB_CHUNK = 512


def group_advantages(rewards: Sequence[float]) -> list[float]:
    """Center within one prompt. Algorithm 1 keeps the relative scale across prompts."""
    baseline = fmean(rewards)
    return [reward - baseline for reward in rewards]


def _selected_logprobs(head: nn.Module, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return -F.cross_entropy(head(hidden).float(), labels, reduction="none")


def completion_states(
    model: GrugMoeForCausalLM, prompt: list[int], response: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair each response token with the hidden state immediately before it."""
    if not prompt or not response:
        raise ValueError("Both prompt and response need at least one token")
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor(prompt + response, device=device)
    hidden = model.model(input_ids=ids[:-1].unsqueeze(0)).last_hidden_state[0, len(prompt) - 1 :]
    hidden = hidden.to(model.lm_head.weight.device)
    labels = ids[len(prompt) :].to(hidden.device)
    return hidden, labels


@torch.no_grad()
def jump_score(
    model: GrugMoeForCausalLM, prompt: list[int], response: list[int], beta: float, positions: list[int] | None = None
) -> float:
    """Equation 1 with lambda=1. The softmax normalizer cancels in the log probability gap."""
    hidden, labels = completion_states(model, prompt, response)
    gaps = []
    for h, y in zip(hidden.split(VOCAB_CHUNK), labels.split(VOCAB_CHUNK), strict=True):
        logits = model.lm_head(h)
        gaps.append(logits.amax(dim=-1).float() - logits.gather(1, y[:, None]).squeeze(1).float())
    values = torch.cat(gaps)
    if positions is not None:
        values = values[positions]
    log_mean = torch.logsumexp(beta * values, dim=0).item() - math.log(len(values))
    return math.exp(-max(0.0, log_mean) / beta)


def completion_logprobs(model: GrugMoeForCausalLM, prompt: list[int], response: list[int]) -> torch.Tensor:
    """Score exactly the generated tokens, rematerializing vocabulary logits chunk by chunk."""
    hidden, labels = completion_states(model, prompt, response)
    return torch.cat(
        [
            checkpoint(_selected_logprobs, model.lm_head, h, y, use_reentrant=False)
            for h, y in zip(hidden.split(VOCAB_CHUNK), labels.split(VOCAB_CHUNK), strict=True)
        ]
    )


def teacher_loss(logprobs: torch.Tensor, advantage: float) -> torch.Tensor:
    """Train on all teacher tokens, including private work and demonstration."""
    return -advantage * logprobs.sum()


def imitation_loss(logprobs: torch.Tensor, slope: float, threshold: float) -> torch.Tensor:
    """Appendix C.2. Recompute detached weights at the current student for each update."""
    weights = torch.sigmoid(slope * (logprobs.detach() - threshold))
    return -(weights * logprobs).sum() / weights.sum()
