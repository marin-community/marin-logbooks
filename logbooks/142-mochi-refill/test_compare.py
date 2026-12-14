# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from .compare import compare


def arm(name, factor, n=16):
    return {
        "attempt": name,
        "partial": n < 16,
        "settings": {"refill": name, "prompts": 32, "limit": 8},
        "steps": [
            {
                "step": step,
                "tokens": 100 * factor,
                "nonzero_adv": 50 * factor,
                "seconds": step,
                "wait": step - 1,
                "verified_ranks": 128,
                "oldest": step // 2,
                "outcomes": {"known": 256, "grade": {"graded": 256}},
            }
            for step in range(1, n + 1)
        ],
    }


def test_speed_is_a_ratio_of_sums_and_includes_every_warm_wait():
    inputs = {"group": arm("g", 0.95), "completion": arm("c", 1)}
    result = compare(inputs, draws=100)
    assert result["at_least_95pct_warm"] == ["group", "completion"]
    assert result["arms"]["group"]["warm"]["tokens_s"] == 95 / 9
    assert result["arms"]["completion"]["warm"]["wait_fraction"] == 8 / 9
    gap = result["ratios"]["group_over_completion"]
    assert gap["warm_block_quantiles"]["4_aligned"] == pytest.approx([0.95] * 3)
    assert gap["warm_block_quantiles"]["8_independent"][0] < 0.95
    mismatch = deepcopy(inputs)
    mismatch["group"]["settings"]["prompts"] = 128
    with pytest.raises(AssertionError):
        compare(mismatch, draws=100)


def test_partial_comparison_aligns_the_prefix_and_has_no_late_estimate():
    inputs = {"group": arm("g", 1), "prefetch": arm("p", 1, 8)}
    result = compare(inputs, draws=100)
    assert result["through"] == 8 and result["arms"]["group"]["late"] is None
    assert result["ratios"]["group_over_prefetch"]["ratio"] == {"all": 1, "early": 1, "warm": 1}
    with pytest.raises(AssertionError):
        compare({**inputs, "prefetch": arm("p", 1, 7)}, draws=100)
