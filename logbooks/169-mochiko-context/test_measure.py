# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .corpus import Example
from .measure import Trial, measure, parse_args, warn_if_short_scaled


class Bigram:
    """Deterministic conditional probabilities for a four-symbol alphabet."""

    transition = np.array([[0.1, 0.1, 0.7, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.4, 0.4, 0.1], [0.2, 0.4, 0.2, 0.2]])

    def score_greedy(self, tokens, positions, targets):
        rows = self.transition[np.take_along_axis(tokens, positions, axis=1)]
        return np.log(np.take_along_axis(rows, targets[..., None], axis=-1)[..., 0]), rows.argmax(axis=-1)


def test_only_continuation_contributes_under_different_prefixes():
    ex = Example("lookup", "1", {"4k": "a", "full": "abc"}, "é!")
    trials = [Trial(ex, "4k", [0], [1, 1]), Trial(ex, "full", [0, 2, 3], [1, 1])]
    short, full = measure(Bigram(), {(4096, 16): trials}, batch_tokens=16384)
    assert full["n_bytes"] == 3
    np.testing.assert_allclose([short["bits"], full["bits"]], -np.log2([0.1 * 0.7, 0.4 * 0.7]))
    assert not short["greedy_exact"] and full["greedy_exact"]
    assert "token_bits" not in short
    args = parse_args("--stage qwen --size qwen --corpus data --out scores --token-losses".split())
    rows = measure(Bigram(), {(4096, 16): trials}, batch_tokens=args.batch_tokens, token_losses=args.token_losses)
    for row, aggregate, probs in zip(rows, (short, full), ([0.1, 0.7], [0.4, 0.7]), strict=True):
        np.testing.assert_allclose(row.pop("token_bits"), -np.log2(probs))
        assert row == aggregate


def test_short_control_warning_counts_preceding_target_tokens_but_excludes_padding():
    ex = Example("agent", "1", {"4k": "x", "full": "y"}, "abc")
    controls = [Trial(ex, "4k", [0] * n, [1, 2, 3]) for n in (4094, 4095)]
    full = Trial(ex, "full", [0] * 6000, [1, 2, 3])
    groups = {controls[0].shape: [controls[0]], full.shape: [controls[1], full]}
    with pytest.warns(UserWarning, match="1/2 4k controls.*at least 4097"):
        warn_if_short_scaled(groups, floor=4096)


def test_qwen_rejects_mochiko_scaling_before_loading_the_corpus(capsys):
    with pytest.raises(SystemExit):
        parse_args("--stage qwen --size qwen --corpus data --out scores --log-scale 4608 0.1 1".split())
    assert "native attention settings" in capsys.readouterr().err


class EvidenceBigram:
    def score_scales(self, recent, full, scales):
        def last_token_distributions(batch):
            tokens, positions, _ = batch
            return Bigram.transition[np.take_along_axis(tokens, positions, axis=1)]

        a, b = np.log(last_token_distributions(recent)), np.log(last_token_distributions(full))
        logits = a + np.asarray(scales)[:, None, None, None] * (b - a)
        normalized = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
        return np.take_along_axis(normalized, full[2][None, ..., None], axis=-1)[..., 0]


def test_evidence_grid_matches_by_document_and_discards_padding():
    ex = Example("book", "1", {"4k": "a", "full": "ba"}, "aa")
    other = Example("code", "2", {"4k": "b", "full": "ba"}, "b")
    trials = [
        Trial(other, "4k", [2], [0]),
        Trial(ex, "full", [2, 0], [1, 1]),
        Trial(ex, "4k", [1], [1, 1]),
        Trial(other, "full", [0, 1], [0]),
    ]
    rows = measure(EvidenceBigram(), {(4096, 512): trials}, batch_tokens=16384, context_scales=(0.5, 1.0, 0.0))
    short, full, _, _ = rows
    assert full["uid"] == short["uid"] == "1"
    np.testing.assert_allclose([short["bits"], full["bits"]], -np.log2([0.7 * 0.7, 0.1 * 0.7]))
    mid = np.sqrt(Bigram.transition[0] * Bigram.transition[1])
    assert dict(full["context_scale_bits"])[0.5] == pytest.approx(-np.log2(mid[1] / mid.sum() * 0.7))
