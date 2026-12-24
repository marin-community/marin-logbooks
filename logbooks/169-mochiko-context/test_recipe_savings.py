# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .budget_scorecard import ARMS
from .forecast_bands import PARENTS
from .recipe_savings import evaluate
from .schedule_end import ENDPOINTS
from .testing_budget import budget_panel
from .triple_forecast import CP4_RUNS, RUNS, SIZES


@pytest.fixture
def pilots(tmp_path):
    corpus, save = budget_panel(tmp_path)
    child = {parent: name for name, parent in PARENTS.items()}

    def write(size, arm, t, *, short=1.0, full=0.95, book_shift=0.0):
        run = CP4_RUNS[size, arm.removesuffix("cp4")] if arm.endswith("cp4") else RUNS[size, arm]
        if size == "d768" and t == 512:
            run = ENDPOINTS[size, arm]
        elif t > 128 and "-128-" in run:
            run = child[run]

        def gain(_, doc):
            return short - full - book_shift * (doc.source == "book" and doc.uid == "3")

        save(size, arm, [t], gain, short_bpb=lambda *_: short, run=run)

    for size in SIZES:
        for arm in ARMS:
            for t in (8, 32, 64, 128, 256, 512):
                write(size, arm, t)
    return corpus, write


def _case(report, size, arm):
    return next(r for r in report.trials if (r.width, r.arm) == (size, arm))


def test_matched_layout_changes_d1536_reference_and_d2048_standard_donor(tmp_path, pilots):
    corpus, write = pilots
    for arm in ("4cp4", "16cp4"):
        for t in (8, 32, 64, 128, 256, 512):
            write("d1536", arm, t, full=0.948 if arm == "4cp4" and t == 512 else 0.95)
    same, reference = evaluate(tmp_path, corpus, matched_cp4=True)
    primary, _ = evaluate(tmp_path, corpus)
    assert _case(reference, "d1536", "16").observed.updates is None
    assert _case(same, "d2048", "4").predictions["blend_128"].choice.updates == 512
    assert _case(primary, "d2048", "4").predictions["blend_128"].choice.updates == 128
    assert _case(same, "d2048", "4g") == _case(primary, "d2048", "4g")


def test_blend_uses_each_recipes_own_donor_for_candidate_and_reference(tmp_path, pilots):
    corpus, write = pilots
    # D1536 changes after 256. D2048 standard borrows this change, while its
    # growing recipes see the flat D1024 donor.
    for arm in ("4", "16", "16g"):
        write("d1536", arm, 512, full=0.948)
    same, reference = evaluate(tmp_path, corpus)
    summary = same.methods["blend_128"]
    assert summary.trials == 12
    assert summary.by_256.false_positives == 3
    assert summary.by_256.false_negatives == 2
    assert "blend_128" not in _case(same, "d768", "4").predictions
    ordinary = _case(same, "d2048", "16").predictions["blend_128"]
    assert ordinary.penalties_256 == pytest.approx({"short": 0, "full": 0.001, "gain": 0.001})
    assert ordinary.choice.updates == 512
    assert _case(same, "d2048", "16g").predictions["blend_128"].choice.updates == 128
    comparison = _case(reference, "d2048", "16g")
    assert comparison.predictions["blend_128"].choice.speedup is None
    assert comparison.observed.speedup == 4


def test_earlier_checkpoint_can_pass_without_the_predicted_stop_passing(tmp_path, pilots):
    corpus, write = pilots
    write("d2048", "16", 256, full=0.949)
    write("d2048", "16", 512, full=0.949)
    # A gain-preserving short and full regression only at 256.
    write("d2048", "4g", 256, short=1.001, full=0.951)
    same, _ = evaluate(tmp_path, corpus)
    early = same.methods["blend_128"]
    assert early.by_256.false_positives == 0
    assert early.at_256.false_positives == 1
    assert early.selected_early_failures == 1
    improving = _case(same, "d2048", "16")
    assert improving.predictions["blend_128"].selected_passed is False
    assert improving.observed.updates == 256
    # OLS for equal log steps gives weights (-2/3, 1/3, 4/3) at step 512.
    late = improving.predictions["log_256"]
    assert late.penalties_256["gain"] == pytest.approx(0.001 / 3)
    assert late.choice.updates == 256
    checkpoint = _case(same, "d2048", "4g")
    assert checkpoint.observed.speedup == 4
    assert not checkpoint.observed.pass_256
    assert checkpoint.predictions["log_256"].choice.updates == 128
    assert checkpoint.predictions["log_256"].choice.speedup == 2


def test_no_cross_recipe_solution_and_both_directions_of_the_quality_guard(tmp_path, pilots):
    corpus, write = pilots
    for t in (128, 256, 512):
        write("d768", "16", t, short=1.002, full=0.952)
    # Gain alone falls at 128. At 256 a misleading gain increase costs short BPB.
    write("d768", "16g", 128, short=0.99925)
    write("d768", "16g", 256, short=1.00075)
    results = {(r.target, r.tolerance): r for r in evaluate(tmp_path, corpus, (0.0005, 0.001))}
    same, reference = results["same", 0.0005], results["4", 0.0005]
    assert _case(same, "d768", "16").observed.updates == 128
    assert _case(reference, "d768", "16").observed.updates is None
    assert _case(reference, "d768", "16").observed.speedup is None
    guarded = _case(same, "d768", "16g")
    assert guarded.observed.updates == 512
    assert guarded.penalties_256["gain"].value == pytest.approx(-0.00075)
    assert _case(results["same", 0.001], "d768", "16g").observed.updates == 128


def test_byte_pooled_pass_rates_repeat_the_decision_on_paired_document_draws(tmp_path, pilots):
    corpus, write = pilots
    # Only the long book worsens. The 256 stop passes on draws omitting it.
    write("d768", "16g", 256, book_shift=0.0016)
    same, _ = evaluate(tmp_path, corpus)
    case = _case(same, "d768", "16g")
    assert case.penalties_256["full"].value == pytest.approx(0.0006)
    assert 0.22 < case.observed.pass_rate_256 < 0.28
    assert case.observed.pass_rate_by_256 == 1
    rate = same.methods["log_256"].at_256.observed_rate
    assert rate.value == rate.low == 15 / 16
    assert rate.high == 1
