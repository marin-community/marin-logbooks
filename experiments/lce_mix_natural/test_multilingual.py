# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the multilingual band selection: the band edges and the sampling plan."""

import pytest

from experiments.lce_mix_natural.multilingual import band_moduli, band_of, kept


@pytest.mark.parametrize(
    "length, band",
    [
        (1_000, None),
        (32_768, None),
        (32_769, 0),
        (65_536, 0),
        (65_537, 1),
        (131_072, 1),
        (131_073, 2),
        (262_144, 2),
        (262_145, 3),
        (1_000_000, 3),
    ],
)
def test_band_edges_are_exclusive_lower_bounds(length, band):
    """A document enters the band only when it is longer than that band's lower bound."""
    assert band_of(length) == band


def test_hash_slice_is_reproducible_and_keeps_roughly_one_in_modulus():
    ids = [f"document-{index}" for index in range(20_000)]
    once = {document for document in ids if kept(document, 7)}
    assert once == {document for document in ids if kept(document, 7)}
    assert len(once) == pytest.approx(len(ids) / 7, rel=0.05)
    assert all(kept(document, 1) for document in ids)


def test_modulus_sizes_each_language_to_its_share():
    """A language ten times over its share is sampled ten times harder, and one under it keeps everything."""
    report = {
        "languages": {
            "big": {"estimated_long_tokens": 25_000_000_000.0},
            "small": {"estimated_long_tokens": 500_000_000.0},
        }
    }
    plan = band_moduli(report, 2_500_000_000.0)
    assert plan == {"big": 10, "small": 1}
