# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .switching import _policies, compare, long_weights, main
from .test_conditional_ensemble import CORRECTED, NATIVE, _mixture
from .test_history_profile import _panel as ordinary_panel
from .test_policy_comparison import _panel as conditional_panel


def _forward(short, long):
    # Independent two-state forward calculation. The transition matrix
    # keeps the state with probability 7/8 and otherwise redraws from 1:2.
    mass = np.array([1 / 3, 2 / 3])
    transition = np.array([[11 / 12, 1 / 12], [1 / 24, 23 / 24]])
    bits = []
    for observation in np.exp2(-np.array([short, long])).T:
        weighted = mass * observation
        bits.append(-np.log2(weighted.sum()))
        mass = weighted @ transition / weighted.sum()
    return np.array(bits)


def test_switch_uses_only_previous_labels_and_handles_extreme_surprise():
    pair = np.array([[4.0, 1.0, 3.0, 1.0, 6.0], [1.0, 5.0, 2.0, 4.0, 1.0]])
    expected = _forward(*pair)
    np.testing.assert_allclose(_policies(pair)[0], expected, atol=1e-14, rtol=0)
    # Both likelihoods would underflow without canceling the common factor.
    np.testing.assert_allclose(_policies(pair + 2048)[0] - 2048, expected, atol=1e-12, rtol=0)
    weights = long_weights(pair)
    for i in range(pair.shape[1]):
        changed = pair.copy()
        changed[0, i:] += 100
        np.testing.assert_array_equal(long_weights(changed)[: i + 1], weights[: i + 1])
        np.testing.assert_array_equal(_policies(changed)[0][:i], _policies(pair)[0][:i])


def test_delayed_control_has_first_observed_token_at_prediction_seventeen():
    pair = np.tile([[1.0], [3.0]], (1, 19))
    switch, _, matched, delayed, _ = _policies(pair)
    # The first observation changes 2/3 long mass to 1/3 posterior, then 3/8.
    assert switch[1] == pytest.approx(-np.log2(5 / 8 * 0.5 + 3 / 8 * 0.125))
    np.testing.assert_allclose(delayed[:17], 2.0)
    np.testing.assert_array_equal(delayed[17:], switch[1:3])
    # Matched uses the same full likelihood update but discounts in log odds.
    odds = 2 ** (1 - 2 * (1 + 7 / 8))
    assert matched[2] == pytest.approx(-np.log2((0.5 + odds * 0.125) / (1 + odds)))


def test_switching_corrections_and_paired_g64_use_the_same_corrected_4k_view(tmp_path):
    corpus, scores, _ = conditional_panel(tmp_path, "book", "code", stage="ctx262k")
    rows = {(r.coefficient, r.reference): r for r in compare(scores, corpus, 0.25) if r.source == "book_code"}
    # Two books contribute ten bytes in total. A single code document has twenty.
    factor = (2 / 10 + 1 / 20) / 2
    for coefficient, bits in ((0.0, NATIVE), (0.25, CORRECTED)):
        level = rows[coefficient, None]
        frozen = rows[coefficient, "frozen"]
        short, full = bits["4k"], bits["full"]
        expected = _forward(short, full).sum() * factor
        assert level.bpb["full"].value == pytest.approx(expected)
        assert level.g4.value == pytest.approx(sum(short) * factor - expected)
        assert frozen.bpb["full"].value == pytest.approx(expected - _mixture(short, full) * factor)
        assert frozen.g4.value == pytest.approx(-frozen.bpb["full"].value)
        # The synthetic 64K and 128K views reuse 32K and 16K losses, respectively.
        for gain, cap in ((level.g16, "16k"), (level.g64, "32k")):
            assert gain.value == pytest.approx(_forward(short, bits[cap]).sum() * factor - expected)
        assert level.bpb["128k"].value == pytest.approx(level.bpb["16k"].value)
        assert frozen.g64.value == pytest.approx(
            level.g64.value - (_mixture(short, bits["32k"]) - _mixture(short, full)) * factor
        )


def test_ordinary_cli_pairs_delayed_contrast_and_token_ranges_over_all_target_bytes(tmp_path, capsys):
    short = [2] * 20
    full = [1] * 16 + [5] * 4
    losses = {"4k": short, "8k": [3] * 20, "full": full}
    scores, corpus = ordinary_panel(tmp_path, [("book", c, c * 20, losses) for c in ("a", "é")])
    args = ["--scores", str(scores), "--corpus", str(corpus)]
    main(args)
    results = {r["reference"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert results[None]["g64"] is results[None]["g16"] is None
    difference = _forward(short, full)
    # Delay through position 16, then incorporate observations one by one.
    weights = np.full(20, 2 / 3)
    for i in range(17, 20):
        w = weights[i - 1]
        weights[i] = (7 / 8) * 2 * w / (1 + w) + 1 / 12
    difference += np.log2((1 - weights) * 0.25 + weights * np.exp2(-np.array(full)))
    delayed = results["delayed"]
    assert delayed["full_first16"]["value"] == pytest.approx(difference[:16].sum() / 30)
    assert delayed["full_after16"]["value"] == pytest.approx(difference[16:].sum() / 30)
    low, high = sorted([difference.sum() / 20, difference.sum() / 40])
    assert delayed["bpb"]["full"] == pytest.approx(dict(value=difference.sum() / 30, low=low, high=high))
    main([*args, "--compact"])
    assert "4k | 8k | full" in capsys.readouterr().out
