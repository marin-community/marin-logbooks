# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from .corpus import Example
from .measure import Trial, _record
from .residual_report import CAPS, GUARD, SMOOTHING, STRENGTHS, compare


def _panel(tmp_path):
    corpus, path = tmp_path / "examples.gz", tmp_path / "scores"
    prompts = {cap: cap for cap in (*CAPS, "full")}
    examples = [
        Example("book", "a", prompts, "x"),
        Example("book", "b", prompts, "yé"),
        Example("code", "a", prompts, "a" * 30),
        Example("code", "b", prompts, "b" * 20),
    ]
    data = "".join(json.dumps(asdict(ex)) + "\n" for ex in examples).encode()
    corpus.write_bytes(gzip.compress(data))
    rows = []
    for ex in examples:
        for cap in prompts:
            active = cap in ("32k", "full")
            trial = Trial(ex, cap, [3] * (GUARD + 2 if active else 4), [5])
            n = len(ex.target.encode())
            row = _record(trial, np.array([-n * np.log(2)]), None, False)
            # The book has unequal byte denominators. The correction saves one bit per document.
            # The foreign correction costs an extra 0.3 bits per byte on every full document.
            own = -1 if ex.source == "book" else -n / 10
            factor = {"4k": 0, "16k": 0, "32k": 0.5, "full": 1.0}[cap]
            slopes = factor * np.array([own, own + 0.3 * n])
            row.update(
                dataset_hash=hashlib.sha256(data).hexdigest(),
                checkpoint="native",
                residual=dict(
                    guard=GUARD,
                    smoothing=SMOOTHING,
                    strengths=STRENGTHS,
                    bank=int(active),
                    donor={"a": "b", "b": "a"}[ex.uid] if active else None,
                    slope_bits=slopes.tolist(),
                    delta_bits=np.outer(slopes, STRENGTHS).tolist(),
                ),
            )
            rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return path, corpus


def test_pooled_byte_losses_equal_domain_weight_and_paired_donor_contrast(tmp_path):
    path, corpus = _panel(tmp_path)
    by_key = {(result.source, result.strength): result for result in compare(path, corpus)}
    book = by_key["book", 1.0]
    assert book.delta_full.value == pytest.approx(-0.5)
    assert book.delta_full.low < book.delta_full.high
    for strength in STRENGTHS:
        result = by_key["book_code", strength]
        assert result.full_derivative_at_zero.value == pytest.approx(-0.3)
        assert result.delta_4k.value == result.delta_16k.value == 0
        assert result.delta_32k.value == pytest.approx(-0.15 * strength)
        assert result.full.value == pytest.approx(1 - 0.3 * strength)
        assert result.delta_gain.value == result.delta_gain16.value == pytest.approx(0.3 * strength)
        # Every paired resample has exactly this difference despite varying book denominators.
        assert result.full_minus_permuted.low == pytest.approx(-0.3 * strength)
        assert result.full_minus_permuted.high == pytest.approx(-0.3 * strength)


def test_report_rejects_self_donors(tmp_path):
    path, corpus = _panel(tmp_path)
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[0]["residual"]["donor"] = rows[0]["uid"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="independent donor"):
        compare(path, corpus)
