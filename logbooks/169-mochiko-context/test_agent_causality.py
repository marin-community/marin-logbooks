# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .agent_causality import check_causality


class CumulativeScorer:
    def causal_logits(self, tokens, positions):
        prefix = np.take_along_axis(tokens.cumsum(axis=1, dtype=np.float32), positions, axis=1)
        return np.stack((prefix, -prefix), axis=-1)


class LookaheadScorer:
    def causal_logits(self, tokens, positions):
        future = np.take_along_axis(tokens, positions + 1, axis=1).astype(np.float32)
        return np.stack((np.zeros_like(future), future), axis=-1)


def test_causal_prefixes_pass_independently_of_batch_size():
    ids = np.arange(1, 110, dtype=np.int32)
    result = check_causality(CumulativeScorer(), ids, cap=64, devices=1)
    assert result["ok"]
    assert result == check_causality(CumulativeScorer(), ids, cap=64, devices=4)
    assert [check["T"] for check in result["checks"]] == [64] * 4 + [33] * 4


def test_one_token_leak_in_one_logit_is_detected_at_every_cut_even_on_repeated_tokens():
    ids = np.ones(52, dtype=np.int32)
    result = check_causality(LookaheadScorer(), ids, cap=64, devices=3)
    assert not result["ok"]
    assert all(check["max_diff"] == 1 for check in result["checks"])
