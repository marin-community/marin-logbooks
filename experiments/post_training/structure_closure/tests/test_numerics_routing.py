# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate expert selection and mixture-weight changes on full sequences."""

import torch

from experiments.post_training.structure_closure.numerics_routing import (
    RouteMode,
    RouterTrace,
    bf16_router_forward,
    decode_traces,
    encode_traces,
)


def route(trace: RouterTrace, logits: torch.Tensor):
    def native(scores, topk, num_groups, group_topk):
        return torch.topk(scores, topk, dim=-1)

    _, selected = trace.get_replay_topk(logits, 2, None, None, native)
    mixture = torch.sigmoid(logits.gather(1, selected))
    mixture = mixture / mixture.sum(dim=-1, keepdim=True)
    probabilities = torch.zeros_like(logits).scatter(1, selected, mixture)
    routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, selected, True)
    return trace.capture_mixture(None, (), (probabilities, routing_map))


def test_fixed_routes_and_mixtures_distinguish_changes_on_prompt_and_response_rows():
    # One prompt row and one response row; both must be fixed by the full trace.
    original = torch.tensor([[4.0, 3.0, 1.0, 0.0], [3.0, 1.0, 2.0, 0.0]])
    changed = torch.tensor([[0.0, 1.0, 3.0, 2.0], [0.0, 3.0, 1.0, 2.0]])
    trace = RouterTrace(None)
    expected, expected_map = route(trace, original)
    frozen = decode_traces(encode_traces({7: trace.observed}))[7]

    trace.begin(RouteMode.CAPTURE, [])
    _, changed_map = route(trace, changed)
    assert not torch.equal(changed_map, expected_map)

    trace.begin(RouteMode.FIXED_ROUTES, frozen)
    live_weights, fixed_map = route(trace, changed)
    assert torch.equal(fixed_map, expected_map)
    assert not torch.equal(live_weights, expected)

    trace.begin(RouteMode.FIXED_MIXTURE, frozen)
    fixed_weights, fixed_map = route(trace, changed)
    torch.testing.assert_close(fixed_weights, expected, rtol=0, atol=0)
    assert torch.equal(fixed_map, expected_map)


def test_full_trace_keeps_variable_microbatch_lengths_and_order_across_repeats():
    first = torch.tensor([[5.0, 1.0, 2.0], [0.0, 3.0, 1.0]])
    second = torch.tensor([[1.0, 2.0, 4.0]])
    trace = RouterTrace(None)
    expected = [route(trace, values)[0] for values in (first, second)]
    frozen = decode_traces(encode_traces({3: trace.observed}))[3]
    for _ in range(2):
        trace.begin(RouteMode.FIXED_ROUTES, frozen)
        actual = [route(trace, values)[0] for values in (first, second)]
        for observed, original in zip(actual, expected, strict=True):
            torch.testing.assert_close(observed, original, rtol=0, atol=0)


def test_router_rounding_precedes_fp32_bias_and_mixture_computation():
    class Router:
        def __init__(self):
            self.logits = torch.tensor([[1.001, 1.003, 1.002]], dtype=torch.float32)
            self.bias = torch.tensor([0.0005, 0.0, 0.00025], dtype=torch.float32)

        def _maintain_float32_expert_bias(self):
            assert self.bias.dtype == torch.float32

        def gating(self, hidden_states):
            return self.logits

        def routing(self, logits, padding_mask):
            indices = (logits + self.bias).topk(2, dim=-1).indices
            weights = torch.sigmoid(logits.gather(1, indices))
            return indices, weights / weights.sum(dim=-1, keepdim=True)

    router = Router()
    original_logits = router.logits.clone()
    native_indices, _ = router.routing(router.logits, None)
    indices, weights = bf16_router_forward(router, torch.zeros((1, 4), dtype=torch.bfloat16))
    assert native_indices.tolist() == [[1, 2]]
    assert indices.tolist() == [[0, 2]]
    torch.testing.assert_close(weights, torch.tensor([[0.5, 0.5]]), rtol=0, atol=0)
    torch.testing.assert_close(router.logits, original_logits, rtol=0, atol=0)
