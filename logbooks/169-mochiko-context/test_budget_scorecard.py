# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from math import sqrt

import numpy as np
import pytest

from .budget_scorecard import PILOTS, Trial, scorecard
from .testing_budget import budget_panel

PREFIX = (8, 32, 64, 128)


def test_unequal_coverage_weights_widths_equally_and_pairs_only_matched_effects(tmp_path):
    corpus, save = budget_panel(tmp_path)
    for size, shifts in (
        ("d512", {"4": 0.01, "4g": 0.05, "16": 0.03, "16g": -0.07}),
        ("d768", {"4": 0.08, "4g": 0.06, "16": 0.10}),
    ):
        for arm, shift in shifts.items():

            def gain(t, doc, delta=shift):
                # Cancel opposite domain moves before absolute errors. Document variation
                # has mean zero by byte weight and is shared by all arms and donors.
                source = -0.1 if doc.source == "book" else 0.1
                noise = -0.003 if doc.uid == "1" else 0.001
                return 0.25 + (delta + source + noise if t == 128 else 0.0)

            save(size, arm, PREFIX, gain)
    rows = {(r.quantity, r.subset): r for r in scorecard(tmp_path, corpus)}
    level = rows["level", "all"].methods["last"].mae
    assert level.value == pytest.approx((0.04 + 0.08) / 2)
    assert level.low < level.value < level.high
    effect = rows["contrast", "all"]
    assert [(t.size, t.arm) for t in effect.trials] == [("d512", "4g"), ("d768", "4g"), ("d768", "16")]
    assert effect.methods["last"].mae.low == pytest.approx(0.03)
    assert effect.methods["last"].mae.high == pytest.approx(0.03)
    transfer = rows["level", "transfer"].methods
    assert transfer["last"].mae.value == pytest.approx(0.08)
    assert transfer["increment"].mae.low == pytest.approx(0.05)
    assert transfer["increment"].mae.high == pytest.approx(0.05)
    paired = rows["contrast", "transfer"]
    assert paired.trials == [Trial("d768", "4g", "d512")]
    # A +.04 donor effect predicts the wrong sign for the -.02 target effect.
    assert paired.methods["increment"].minus_last.low == pytest.approx(0.04)
    assert paired.methods["blend"].minus_inverse_root.high == pytest.approx(0.02)


def test_long_horizons_use_only_the_128_prefix_and_nearest_available_smaller_width(tmp_path):
    corpus, save = budget_panel(tmp_path)

    def gain(t, doc):
        return 0.25 - 0.2 / sqrt(t) + (0.03 if t == 256 else 0)

    save("d1024", "4", PREFIX, gain)
    save("d1024", "4", (256, 512, 1024), gain, run="cg169-d1024-65k-x4-1024-from128-024c8e0d")
    save("d1536", "4", PREFIX, gain)
    save("d2048", "4", (*PREFIX, 256, 512), gain)
    child = "cg169-d2048-65k-x4-2048-p2048-gb200-from512-12345678"
    save("d2048", "4", (1024, 2048), gain, run=child)
    with pytest.raises(ValueError, match="Unverified continuation"):
        scorecard(tmp_path, corpus)
    rows = scorecard(tmp_path, corpus, resume={child: PILOTS["d2048", "4"]})
    levels = {(r.target, r.subset): r for r in rows if r.quantity == "level"}
    assert levels[128, "transfer"].trials[-1] == Trial("d2048", "4", "d1536")
    assert levels[512, "transfer"].trials == [Trial("d2048", "4", "d1024")]
    assert (2048, "transfer") not in levels
    assert levels[256, "all"].methods["inverse_root"].mae.value == pytest.approx(0.03)
    late = levels[2048, "all"].methods
    assert late["inverse_root"].mae.high == pytest.approx(0.0, abs=1e-12)
    assert late["last"].mae.value == pytest.approx(0.2 * (1 / sqrt(128) - 1 / sqrt(2048)))
    fitted = np.polyfit(np.log(PREFIX), 0.25 - 0.2 / np.sqrt(PREFIX), 1)
    assert late["log"].mae.value == pytest.approx(abs(np.polyval(fitted, np.log(2048)) - gain(2048, None)))

    # Fix the comparison through 512 before permitting access to the unverified continuation.
    balanced = scorecard(tmp_path, corpus, metric="full", balanced_through=512)
    transfers = [r for r in balanced if r.subset == "transfer"]
    assert [r.target for r in transfers] == [128, 256, 512]
    assert all(r.trials == [Trial("d2048", "4", "d1024")] for r in transfers)
    assert transfers[1].methods["inverse_root"].mae.value == pytest.approx(0.03)


def test_different_shuffle_or_inference_settings_cannot_replace_the_primary_pilot(tmp_path):
    corpus, save = budget_panel(tmp_path)

    def gain(t, doc):
        return 0.2

    save("d512", "16", PREFIX, gain, run="cg169-d512-65k-x16-128-eeb7d6fd")
    with pytest.raises(ValueError, match="primary trajectory"):
        scorecard(tmp_path, corpus)
    save("d512", "16", PREFIX, gain, qk=1.5)
    with pytest.raises(ValueError, match="inference settings"):
        scorecard(tmp_path, corpus)
