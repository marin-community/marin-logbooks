# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from . import test_budget_scorecard
from .history_ensemble import Rule, causal_bits, compare

panel = test_budget_scorecard.panel


def test_bayes_predictive_equals_marginal_likelihood_at_every_cap():
    prob = np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4], [0.2, 0.3, 0.7]])
    bits = causal_bits(-np.log2(prob), Rule(0.5, 1, 1))
    for k in range(1, 4):
        prior = 2.0 ** np.arange(k)
        expected = prior @ np.cumprod(prob[:k], axis=1) / prior.sum()
        np.testing.assert_allclose(np.exp2(-np.cumsum(bits[k - 1])), expected, rtol=1e-13)


def test_discounting_starts_from_scratch_at_each_document():
    bits = np.array([[5.0, 3.0, 1.0, 1.0], [1.0, 3.0, 3.0, 5.0]])
    rule = Rule(1.0, 0.25, 0.5)
    loss = causal_bits(bits, rule)
    np.testing.assert_array_equal(loss[0], bits[0])
    # The odds double after observing token zero, then decay toward one.
    weight = np.sqrt(2) / (1 + np.sqrt(2))
    np.testing.assert_allclose(np.exp2(-loss[1, 2]), (1 - weight) / 2 + weight / 8)
    fresh = causal_bits(bits[:, 2:], rule)
    np.testing.assert_allclose(np.exp2(-fresh[1, 0]), 0.5 * (0.5 + 0.125))


def test_possible_next_tokens_sum_to_one_without_using_future_or_longer_windows():
    prefix = np.array([[0.5, 2], [0.5, 4], [0.25, 1]])
    distributions = np.array([[0.3, 0.1, 0.6], [0.9, 0.01, 0.09], [0.12, 0.54, 0.34]])
    rule = Rule(0.25, 0.25, 0.9375)
    results = [causal_bits(np.c_[prefix, -np.log2(p)], rule) for p in distributions.T]
    np.testing.assert_allclose(np.exp2(-np.stack(results)[:, :, -1]).sum(axis=0), np.ones(3))
    for result in results:
        np.testing.assert_array_equal(result[:2, :-1], causal_bits(prefix[:2], rule))


def test_extreme_odds_cannot_overflow():
    loss = causal_bits(np.array([[0.0, 50_000.0], [50_000.0, 0.0]]), Rule(1, 1, 1))
    np.testing.assert_allclose(loss[1], [1.0, 49999.0], atol=1e-10)


def test_frozen_byte_denominators_and_cross_domain_average(tmp_path, panel):
    corpus, save = panel
    save("d768", "4", [128], lambda t, doc: 0.5)
    path = tmp_path / "cg169-p65-d768-65x4-u128-a.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for r in rows:
        r["token_bits"] = [r["bits"] / r["n_tokens"]] * r["n_tokens"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = compare(path, corpus, ("4k", "full"))
    # For equal weights, the shorter view has relative probability 2**(-0.5)
    # in the one-byte domain and 2**(-1) in the two-byte domain.
    mean_cost = (-np.log2((1 + 2**-0.5) / 2) - np.log2(0.75) / 2) / 2
    combined = next(r for r in result if r.source == "book_code" and r.cap == "full" and r.rule == Rule(1, 0, 0))
    assert combined.delta_gain_from_4k.value == pytest.approx(-mean_cost)
    assert combined.delta_loss.low == pytest.approx(mean_cost)
    assert combined.delta_loss.high == pytest.approx(mean_cost)
    rows[0]["token_bits"][0] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Inconsistent"):
        compare(path, corpus, ("4k", "full"))
