# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from math import log2

import pytest

from . import test_budget_scorecard
from .budget_scorecard import PARENTS, PILOTS
from .paired_transfer import scorecard

panel = test_budget_scorecard.panel
LEVELS = {
    "d768": {"4": 0.20, "16": 0.23, "4g": 0.32, "16g": 0.33},
    "d1024": {"4": 0.25, "16": 0.29, "4g": 0.35, "16g": 0.38},
    "d1536": {"4": 0.30, "16": 0.38},
    "d2048": {"4": 0.31, "16g": 0.37},
}


@pytest.fixture
def pilots(panel):
    corpus, save = panel
    continuations = {parent: child for child, parent in PARENTS.items()}
    for size, levels in LEVELS.items():
        later = {"d768": (256, 384), "d1024": (256, 512, 1024), "d1536": (), "d2048": (256, 512)}[size]
        for arm, base in levels.items():
            slope = {"d768": 0.01, "d1024": 0.02, "d1536": 0.0, "d2048": 0.03}[size]
            if arm == "16g":
                slope += {"d768": 0.0, "d1024": 0.01, "d2048": 0.02}[size]
            offset = 0.06 if (size, arm) == ("d1536", "16") else 0

            def gain(t, doc, level=base, rate=slope, domain=offset):
                # The byte-weighted noise cancels across runs on every shared draw.
                noise = -0.003 if doc.uid == "1" else 0.001
                return level + rate * log2(t / 128) + noise + (domain if doc.source == "book" else -domain)

            save(size, arm, (8, 32, 64, 128), gain)
            save(size, arm, later, gain, run=continuations.get(PILOTS[size, arm]))
    return corpus, save


def test_transfer_uses_same_attention_and_pools_domains_before_scoring_widths(tmp_path, pilots):
    corpus, _ = pilots
    forecasts, tables = scorecard(tmp_path, corpus)
    corners = {(r.arm, r.update): r for r in forecasts if r.domain == "book_code" and r.quantity == "corner"}
    standard = corners["16", 128]
    growing = corners["4g", 128]
    assert standard.predictions["exposure"].value == pytest.approx(0.35)
    assert growing.predictions["exposure"].value == pytest.approx(0.34)
    assert growing.predictions["direct_vs_4"].value == pytest.approx(0.41)
    assert growing.corner_minus_4 is not None
    assert growing.corner_minus_4.low == pytest.approx(0.03)
    assert growing.corner_minus_4.high == pytest.approx(0.03)

    # Four d1024 errors receive one half of the weight. The single d1536
    # error is +.02 on code and -.10 on books, hence -.04 before abs.
    results = {t.domain: t.methods["exposure"].mae for t in tables if t.name == "corner"}
    first = (0.01 + 0.01 + 0.02 + 0.03) / 4
    assert results["book"].value == pytest.approx((first + 0.10) / 2)
    assert results["code"].value == pytest.approx((first + 0.02) / 2)
    assert results["book_code"].value == pytest.approx((first + 0.04) / 2)
    only_growing = next(t for t in tables if t.name == "corner_4g" and t.domain == "book_code")
    assert only_growing.methods["exposure"].mae.value == pytest.approx(0.025)
    assert only_growing.methods["direct_vs_4"].mae.value == pytest.approx(0.02)


def test_frozen_and_rolling_doublings_keep_distinct_origins_and_matched_subsets(tmp_path, pilots):
    corpus, _ = pilots
    _, tables = scorecard(tmp_path, corpus)
    scores = {t.name: t for t in tables if t.domain == "book_code"}
    fixed = scores["fixed_level"].methods
    # Mean slope miss .0125 over 1/2/3 doublings and .015 over 1/2, respectively.
    expected = (0.0125 * 2 + 0.015 * 1.5) / 2
    assert fixed["slope"].mae.value == pytest.approx(expected)
    assert fixed["hold"].primary_minus_method.high == pytest.approx(expected - (0.0225 * 2 + 0.04 * 1.5) / 2)
    assert scores["rolling_level"].methods["slope"].mae.value == pytest.approx((0.0125 + 0.015) / 2)
    assert scores["matched_contrast"].trials == 5
    assert "increment" not in fixed
    assert scores["matched_level"].methods["increment"].mae.value == pytest.approx((0.0125 + 0.015 * 1.5) / 2)


def test_shared_slope_preserves_the_measured_pair_gap_on_every_draw(tmp_path, pilots):
    corpus, _ = pilots
    forecasts, tables = scorecard(tmp_path, corpus)
    rates = {
        (r.quantity, r.arm, r.update): r.predictions["shared_slope"]
        for r in forecasts
        if r.domain == "book_code" and r.quantity != "corner"
    }
    # The two d1024 donors gain .02 and .03 per doubling. Both target arms
    # receive .025 per doubling from .37 and .47, their levels at 512.
    for t, n in ((1024, 1), (2048, 2)):
        assert rates["level", "4", t].value == pytest.approx(0.37 + n * 0.025)
        assert rates["level", "16g", t].value == pytest.approx(0.47 + n * 0.025)
        gap = rates["contrast", "16g", t]
        assert [gap.low, gap.value, gap.high] == pytest.approx([0.10] * 3)

    scores = {t.name: t for t in tables if t.domain == "book_code"}
    assert scores["fixed_pair_level"].methods["shared_slope"].mae.value == pytest.approx(0.015 * 1.75)
    assert scores["rolling_pair_level"].methods["shared_slope"].mae.value == pytest.approx(0.015)
    # At d1024 the observed gap grows by .01 per doubling and at d2048 by .02.
    fixed = scores["fixed_pair_contrast"].methods
    assert fixed["shared_slope"].mae.value == pytest.approx((0.01 * 2 + 0.02 * 1.5) / 2)
    assert fixed["slope"].primary_minus_method.low == pytest.approx(0.0075)
    assert scores["rolling_pair_contrast"].methods["shared_slope"].mae.value == pytest.approx(0.015)


def test_sealed_files_are_read_only_by_request_and_verification_does_not_refit(tmp_path, pilots):
    corpus, save = pilots
    for tag, t in (("16", 128), ("4", 1024)):
        (tmp_path / f"cg169-p65-d2048-65x{tag}-u{t}-a.jsonl").write_text("sealed")
    blind, _ = scorecard(tmp_path, corpus)
    assert all(row.actual is None for row in blind)
    for arm in ("16", "4g"):
        save("d2048", arm, (128,), lambda t, doc: 0.35)
    parents = {}
    for arm, variant, measured in (("4", "4-2048-p2048", 0.40), ("16g", "16-2048-p2048-growing", 0.52)):
        child = f"cg169-d2048-65k-x{variant}-gb200-from512-12345678"
        parents[child] = PILOTS["d2048", arm]
        save("d2048", arm, (1024,), lambda t, doc, y=measured: y, run=child)
    with pytest.raises(ValueError, match="Unverified continuation"):
        scorecard(tmp_path, corpus, verify_late=1024)
    verified, _ = scorecard(tmp_path, corpus, resume=parents, verify_corners=128, verify_late=1024)
    assert [r.predictions for r in verified] == [r.predictions for r in blind]
    rows = {(r.quantity, r.arm, r.update): r for r in verified if r.domain == "book_code"}
    assert rows["corner", "4g", 128].actual is not None
    assert rows["corner", "4g", 256].actual is None
    contrast = rows["contrast", "16g", 1024]
    assert contrast.error is not None
    assert contrast.error.value == pytest.approx(0.11 - 0.12)
    late = rows["level", "16g", 2048]
    assert late.predictions["slope"].value == pytest.approx(0.47 + 2 * 0.03)
    assert late.actual is None


def test_single_late_arm_keeps_the_other_sealed_and_scores_each_endpoint_from_512(tmp_path, pilots):
    corpus, save = pilots
    child = "cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148"
    for update in (1024, 2048):
        (tmp_path / f"cg169-p65-d2048-65x4-u{update}-a.jsonl").write_text("sealed")
    save("d2048", "16g", (1024, 2048), lambda t, doc: 0.50 if t == 1024 else 0.48, run=child)
    forecasts, tables = scorecard(
        tmp_path,
        corpus,
        resume={child: PILOTS["d2048", "16g"]},
        verify_late=2048,
        verify_late_arm="16g",
    )
    verified = [r for r in forecasts if r.actual is not None and r.domain == "book_code"]
    assert [(r.quantity, r.arm, r.update) for r in verified] == [("level", "16g", 1024), ("level", "16g", 2048)]
    assert verified[-1].predictions["hold"].value == pytest.approx(0.47)
    scores = {t.name: t.methods for t in tables if t.domain == "book_code"}
    assert "verified_contrast" not in scores
    # The donor adds .03 per doubling from .47, hitting .50 then missing .48 by .05.
    assert scores["verified_level"]["slope"].mae.value == pytest.approx(0.025)
    endpoint = scores["verified_level_16g_2048"]
    assert endpoint["slope"].mae.value == pytest.approx(0.05)
    advantage = endpoint["hold"].primary_minus_method
    # The errors have opposite signs. Shared document offsets of -.003 to .001 count twice.
    assert (advantage.value, advantage.low, advantage.high) == pytest.approx([0.04, 0.034, 0.042])
