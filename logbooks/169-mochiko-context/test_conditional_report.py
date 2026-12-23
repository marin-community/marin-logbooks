# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .conditional_report import ARMS, TEMPERATURE, compare
from .residual_report import GUARD, SMOOTHING
from .testing_policy import residual_panel


@pytest.fixture
def scores(tmp_path):
    path, corpus = residual_panel(tmp_path)
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows:
        previous = row.pop("residual")
        # Unequal byte denominators. Every full-context arm saves one bit per book
        # and 0.1 bits per code byte, with a constant paired difference for each control.
        scale = {"4k": 0, "16k": 0, "32k": 0.5, "full": 1}[row["condition"]]
        bits = row["n_bytes"]
        delta = {name: -scale * (1 if row["source"] == "book" else bits / 10) for name in ARMS}
        delta["global_05"] += scale * bits * 0.03
        delta["global_025"] += scale * bits * 0.04
        row["conditional"] = dict(
            guard=GUARD,
            smoothing=SMOOTHING,
            temperature=TEMPERATURE,
            arms=ARMS,
            bank=previous["bank"],
            delta_bits=delta,
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path, corpus


def test_normalized_byte_losses_and_paired_comparisons_to_both_global_controls(scores):
    by_key = {(row.source, row.arm): row for row in compare(*scores)}
    book = by_key["book", "primary"]
    assert book.delta_full.value == pytest.approx(-0.5)
    assert book.delta_full.low < book.delta_full.high
    result = by_key["book_code", "primary"]
    assert result.delta_4k.value == result.delta_16k.value == 0
    assert result.delta_32k.value == pytest.approx(-0.15)
    assert result.full.value == pytest.approx(0.7)
    assert result.gain.value == result.delta_gain16.value == pytest.approx(0.3)
    for comparison, expected in [(result.full_minus_global_05, -0.03), (result.full_minus_global_025, -0.04)]:
        assert comparison.low == pytest.approx(expected)
        assert comparison.high == pytest.approx(expected)


def test_report_rejects_changed_losses_under_the_guard(scores):
    path, corpus = scores
    rows = list(map(json.loads, path.read_text().splitlines()))
    short = next(row for row in rows if row["condition"] == "16k")
    short["conditional"]["delta_bits"]["primary"] = 0.1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Invalid conditional loss"):
        compare(path, corpus)


def test_all_prompt_correction_charges_short_window_gains(scores):
    path, corpus = scores
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows:
        correction = row["conditional"]
        correction.update(guard=0, bank=row["prompt_tokens"] - 1, temperature=32)
        if row["condition"] == "4k":
            correction["delta_bits"]["primary"] = -row["n_bytes"] * 0.2
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="settings"):
        compare(path, corpus)
    results = compare(path, corpus, guard=0, temperature=32)
    mean = next(r for r in results if r.source == "book_code" and r.arm == "primary")
    assert mean.delta_gain.value == pytest.approx(0.1)
    assert mean.delta_full.value == pytest.approx(-0.3)
