# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Full-sequence routing capture for the bounded, forward-only numerical probe."""

import io
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch


class RouteMode(StrEnum):
    CAPTURE = "capture"
    FIXED_ROUTES = "fixed_routes"
    FIXED_MIXTURE = "fixed_mixture"


@dataclass(frozen=True)
class RouteTrace:
    experts: torch.Tensor
    mixture: torch.Tensor


def bf16_router_forward(router, hidden_states: torch.Tensor, padding_mask=None):
    """Match pinned vLLM Hero's rounding before FP32 query bias and sigmoid."""
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("Router rounding diagnostic requires BF16 activations")
    router._maintain_float32_expert_bias()
    logits = router.gating(hidden_states)
    if logits.dtype != torch.float32:
        raise ValueError("Baseline router dot must produce FP32 logits")
    logits = logits.to(hidden_states.dtype).float()
    return router.routing(logits, padding_mask)


class RouterTrace:
    """Capture the actual ordered experts and normalized combine weights.

    Each call is one microbatch in the router's sequence-major token order.
    The probe uses TP1/CP1 and microbatch1, so all real prompt and response
    positions are represented, with no padding after left-padding removal.
    """

    def __init__(self, original):
        self.original = original
        self.mode = RouteMode.CAPTURE
        self.frozen: list[RouteTrace] = []
        self.observed: list[RouteTrace] = []
        self.selected: torch.Tensor | None = None

    def begin(self, mode: RouteMode, frozen: list[RouteTrace]) -> None:
        self.mode = mode
        self.frozen = frozen
        self.observed = []
        self.selected = None

    def get_replay_topk(self, scores, topk, num_groups, group_topk, default_compute_topk):
        if self.original is None:
            probabilities, selected = default_compute_topk(scores, topk, num_groups, group_topk)
        else:
            probabilities, selected = self.original.get_replay_topk(
                scores, topk, num_groups, group_topk, default_compute_topk
            )
        if self.mode is not RouteMode.CAPTURE:
            selected = self.frozen[len(self.observed)].experts.to(device=scores.device, dtype=torch.long)
            if selected.shape != (len(scores), topk):
                raise ValueError("Fixed routing changed the full microbatch token layout")
            probabilities = scores.gather(1, selected)
        self.selected = selected
        return probabilities, selected

    def capture_mixture(self, module, inputs, output):
        probabilities, routing_map = output
        if self.selected is None or not routing_map.gather(1, self.selected).all():
            raise ValueError("Router output disagrees with its selected experts")
        if self.mode is RouteMode.FIXED_MIXTURE:
            weights = self.frozen[len(self.observed)].mixture.to(probabilities)
            probabilities = torch.zeros_like(probabilities).scatter(1, self.selected, weights)
        weights = probabilities.gather(1, self.selected)
        if not torch.isfinite(weights).all():
            raise ValueError("Router mixture contains nonfinite values")
        self.observed.append(RouteTrace(self.selected.detach().cpu(), weights.detach().cpu()))
        self.selected = None
        return probabilities, routing_map


def encode_traces(traces: dict[int, list[RouteTrace]]) -> bytes:
    arrays = {}
    for layer, calls in traces.items():
        for call, trace in enumerate(calls):
            arrays[f"layer{layer}_call{call}_experts"] = trace.experts.numpy().astype(np.int16)
            arrays[f"layer{layer}_call{call}_mixture"] = trace.mixture.numpy()
    destination = io.BytesIO()
    np.savez_compressed(destination, **arrays)
    return destination.getvalue()


def decode_traces(content: bytes) -> dict[int, list[RouteTrace]]:
    result: dict[int, list[RouteTrace]] = {}
    with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
        layers = sorted({int(key.split("_")[0].removeprefix("layer")) for key in arrays})
        for layer in layers:
            calls = sorted(
                int(key.split("_")[1].removeprefix("call"))
                for key in arrays
                if key.startswith(f"layer{layer}_") and key.endswith("_experts")
            )
            if calls != list(range(len(calls))):
                raise ValueError("Full-route archive has missing microbatch calls")
            result[layer] = [
                RouteTrace(
                    torch.from_numpy(arrays[f"layer{layer}_call{call}_experts"].astype(np.int64)),
                    torch.from_numpy(arrays[f"layer{layer}_call{call}_mixture"].copy()),
                )
                for call in calls
            ]
    return result
