# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .residual_report import STRENGTHS, compare
from .testing_policy import residual_panel


def test_pooled_byte_losses_equal_domain_weight_and_paired_donor_contrast(tmp_path):
    path, corpus = residual_panel(tmp_path)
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
    path, corpus = residual_panel(tmp_path)
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[0]["residual"]["donor"] = rows[0]["uid"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="independent donor"):
        compare(path, corpus)
