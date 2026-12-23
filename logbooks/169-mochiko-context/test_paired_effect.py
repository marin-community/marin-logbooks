# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from . import test_budget_scorecard
from .paired_effect import effects

panel = test_budget_scorecard.panel


def test_paired_domains_and_seeds_share_document_draws(tmp_path, panel):
    corpus, save = panel
    paths = []
    for arm, slope, offset in [("4", 0, 0), ("16g", 1, 0.08), ("16", 0, 0), ("4g", -1, 0.04)]:

        def gain(t, doc, a=slope, b=offset):
            # Weighted by bytes, the signed perturbation within each source averages to zero.
            jitter = 0.03 if doc.uid == "1" else -0.01
            return 0.1 + (0.02 if doc.source == "book" else 0) + a * jitter + b

        save("d768", arm, [128], gain)
        paths.append(tmp_path / f"cg169-p65-d768-65x{arm}-u128-a.jsonl")
    pairs = [(paths[0], paths[1]), (paths[2], paths[3])]
    result = {e.metric: e for e in effects(pairs, corpus, ["book", "code"], ["4k"])}
    g = result["gain_4k"]
    assert g.reference.value == pytest.approx(0.11)
    assert [x.value for x in g.by_pair] == pytest.approx([0.08, 0.04])
    assert g.by_pair[0].low < g.by_pair[0].high
    assert g.change.low == pytest.approx(0.06)
    assert g.change.high == pytest.approx(0.06)
    assert g.interaction is not None
    assert g.interaction.value == pytest.approx(-0.04)
    assert g.interaction.low < g.interaction.high
    assert result["full"].change.value == pytest.approx(-0.06)
    assert result["4k"].change.value == pytest.approx(0)
