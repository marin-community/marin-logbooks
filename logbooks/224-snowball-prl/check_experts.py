# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare grouped student adaptation and gradients with explicit routed matrix products."""

import torch
import torch.nn.functional as F

from experiments.post_training.pedagogical_rl.experts import ExpertProjection


def main() -> None:
    torch.manual_seed(44)
    torch.set_num_threads(1)
    weight = torch.nn.Parameter(torch.randn(3, 64, 128))
    layer = ExpertProjection(weight, rank=64)
    with torch.no_grad():
        layer.right.normal_(std=0.02)
    x = torch.randn(48, 128, requires_grad=True)
    offsets = torch.tensor([16, 16, 48], dtype=torch.int32)
    result = layer(x, offsets)
    # No tokens reached expert one. Check both populated routes and the zero gradient on the idle one.
    expected = torch.cat([F.linear(x[:16], layer.merged()[0]), F.linear(x[16:], layer.merged()[2])])
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=2e-5)
    variables = (x, layer.left, layer.right)
    grad = torch.randn_like(result)
    actual = torch.autograd.grad(result, variables, grad)
    reference = torch.cat(
        [
            F.linear(rows, weight[i]) + 2 * F.linear(F.linear(rows, layer.left[i]), layer.right[i])
            for i, rows in [(0, x[:16]), (2, x[16:])]
        ]
    )
    for got, want in zip(actual, torch.autograd.grad(reference, variables, grad), strict=True):
        torch.testing.assert_close(got, want)
    print("PASS: stacked adapter outputs and gradients, including an empty route")


if __name__ == "__main__":
    main()
