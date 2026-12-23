# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .budget_decision import evaluate as baseline
from .budget_scorecard import PILOTS
from .forecast_bands import PARENTS
from .pooled_budget import evaluate, project
from .schedule_end import ENDPOINTS
from .testing_budget import budget_panel

UNIT = 1 / 4096
# Changes to (mean of the two losses, gain) from 128 to 512, by arm.
CHANGES = {
    "d768": ((0, 2), (4, 20)),
    "d1024": ((30, 50), (-20, 8)),
    "d1536": ((90, 4), (-90, -12)),
    "d2048": ((2.5, 3), (0.5, 3)),
}


@pytest.fixture
def pilots(tmp_path):
    corpus, save = budget_panel(tmp_path)
    child = {parent: run for run, parent in PARENTS.items()}

    def write(size, arm, t, shift=0, *, pilot=None):
        index = int(arm.startswith("16"))
        run = pilot or PILOTS[size, arm]
        if t == 512 and size == "d768":
            run = ENDPOINTS[size, arm]
        elif t > 128 and "-128-" in run:
            run = child[run]
        midpoint, gain = 0, 0
        if size == "d2048" and t == 32:
            midpoint, gain = ((-6, -4), (2, 4))[index]
        if t == 512:
            midpoint, gain = CHANGES[size][index]

        def short(_, doc):
            # Noise cancels under byte pooling but varies on paired document draws.
            noise = (3 if doc.uid == "1" else -1) if size == "d2048" and t == 512 else 0
            return 1 + (midpoint + gain / 2 + shift + noise) * UNIT

        save(size, arm, [t], lambda *_: gain * UNIT, short_bpb=short, run=run)

    for size in CHANGES:
        for arm in ("4", "16", "4g", "16g"):
            if size == "d1536" and arm.endswith("g"):
                continue
            for t in (8, 32, 64, 128, 256, 512):
                write(size, arm, t)
    return corpus, write


def test_new_pilot_checks_one_horizon_without_reading_the_larger_width(tmp_path, pilots):
    corpus, write = pilots
    pilot = "cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67"
    for t in (8, 32, 64, 128):
        write("d1536", "16g", t, pilot=pilot)
    (tmp_path / "cg169-p65-d2048-65x16g-u512-a.jsonl").write_text("sealed")
    predictions = project(tmp_path, corpus, pilot=pilot, arm="16g", design="growing", origin=128)
    pooled = next(r for r in predictions if r.target == 512 and r.method == "pooled")
    assert pooled.donors == ("d768", "d1024")
    assert pooled.forecast["gain"].value == 7 * UNIT
    assert pooled.error is None
    write("d1536", "16g", 256, shift=12, pilot=pilot)
    verified = project(tmp_path, corpus, pilot=pilot, arm="16g", design="growing", origin=128, through=256)
    for before, after in zip(predictions, verified, strict=True):
        assert before.forecast == after.forecast
        assert before.chosen_updates == after.chosen_updates
        if after.target == 256:
            assert after.error["short"].value == after.forecast["short"].value - (1 + 12 * UNIT)
        else:
            assert after.actual is None


def test_midpoint_pools_within_width_before_median_and_gain_stays_arm_specific(tmp_path, pilots):
    corpus, write = pilots
    report = evaluate(tmp_path, corpus)
    high = {row.arm: row for row in report.trials if row.width == "d2048"}
    # Donor midpoints 2,5,0 give 2. Gains give 4 and 8. The target's
    # inverse-root contributions are (3,2) and (-1,-2), before averaging.
    for arm, short, full in (("4", 4, 1), ("16", 2, -1)):
        y = high[arm].forecast_512["pooled"]
        assert y == {"short": 1 + short * UNIT, "full": 1 + full * UNIT, "gain": 3 * UNIT}
        assert y == high[arm].actual_512
    assert report.mean_max_error_by_width["d2048"]["pooled"] == 0
    assert report.performance["pooled"]["short_mae"].low < report.performance["pooled"]["short_mae"].high
    # Move both d1536 midpoint changes up, so d1024's midpoint becomes
    # the median. A true width deletion removes the shock in every role.
    for arm in ("4", "16"):
        write("d1536", arm, 512, shift=100)
    shifted = evaluate(tmp_path, corpus)
    assert shifted.mean_max_error_without_width["d1536"] == report.mean_max_error_without_width["d1536"]
    assert shifted.mean_max_error_by_width["d2048"]["pooled"] == 1.5 * UNIT


@pytest.mark.parametrize(("design", "origin"), [("pair", 128), ("standard", 256), ("growing", 256)])
def test_replay_matches_existing_comparators_and_sealed_choices(tmp_path, pilots, design, origin):
    corpus, _ = pilots
    replay = evaluate(tmp_path, corpus, design=design, origin=origin)
    reference = baseline(tmp_path, corpus, design=design, origin=origin)
    for method in ("hold", "blend", "increment"):
        results = replay.performance[method]
        assert results["saved"] == reference.performance[method].fraction_saved
        assert results["decision_miss"] == reference.performance[method].fraction_missing_target
        assert results["excess"] == reference.performance[method].mean_excess_bpb
        if method != "increment":
            delta = replay.pooled_minus[method]
            for key, metric in results.items():
                assert delta[key].value == pytest.approx(replay.performance["pooled"][key].value - metric.value)
    for path in tmp_path.glob("*d2048-*.jsonl"):
        if int(path.name.split("-u")[1].split("-")[0]) > origin or "65x4g-" in path.name:
            path.write_text("sealed")
    frozen = evaluate(tmp_path, corpus, design=design, origin=origin, recipient="d2048")
    assert not frozen.performance
    for trial in frozen.trials:
        observed = next(t for t in replay.trials if t.width == trial.width and t.arm == trial.arm)
        assert trial.forecast_512 == observed.forecast_512
        assert trial.actual_512 is None and trial.met_target is None
        assert trial.chosen_updates == {k: v for k, v in observed.chosen_updates.items() if k != "oracle"}


def test_growing_borrows_both_donor_arms_but_never_the_recipients_other_arm(tmp_path, pilots):
    corpus, _ = pilots
    (tmp_path / "cg169-p65-d1024-65x4g-u8-a.jsonl").write_text("sealed")
    result = evaluate(tmp_path, corpus, design="growing", recipient="d1024")
    (trial,) = result.trials
    # d768 changes midpoint by 2 on average and gain by 20 on 16g.
    # A flat recipient prefix halves this to 1 and 10.
    assert trial.forecast_512["pooled"] == {"short": 1 + 6 * UNIT, "full": 1 - 4 * UNIT, "gain": 10 * UNIT}
    (tmp_path / "cg169-p65-d768-65x4g-u512-a.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="65x4g-u512"):
        evaluate(tmp_path, corpus, design="growing", recipient="d1024")
