# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .budget_decision import evaluate
from .budget_scorecard import PILOTS
from .forecast_risk import CONTINUATIONS
from .schedule_end import ENDPOINTS
from .testing_budget import budget_panel


@pytest.fixture
def trajectories(tmp_path):
    corpus, save = budget_panel(tmp_path)
    children = {parent: child for child, parent in CONTINUATIONS.items()}
    # The donor saturates after a different number of steps at each width.
    for size, onset in (("d768", 1024), ("d1024", 512), ("d1536", 256), ("d2048", 512)):
        parent = PILOTS[size, "4"]
        for t in (8, 32, 64, 128, 256, 512):
            run = parent
            if t > 128 and "-128-" in parent:
                run = children[parent]
            if size == "d768" and t == 512:
                run = ENDPOINTS[size, "4"]
            # At d2048 the apparent extra gain is entirely from a 4K regression.
            bad_short = size == "d2048" and t < onset
            short = 1.25 + 0.0025 * bad_short
            full = 1.2 + 0.0025 * (t < onset and not bad_short)
            save(size, "4", [t], lambda *_, gain=short - full: gain, short_bpb=lambda *_, loss=short: loss, run=run)
    return corpus


def test_sealed_choice_requires_both_absolute_losses_and_gain(tmp_path, trajectories):
    (tmp_path / "cg169-p65-d2048-65x4-u256-a.jsonl").write_text("sealed")
    result = evaluate(tmp_path, trajectories, design="standard", recipient="d2048")
    choices = {row.method: row for row in result.choices}
    # Flat recipient prefix, donor improved at 256, then stayed flat.
    assert choices["blend"].updates == 256
    assert choices["blend"].measured_gaps is None
    assert choices["hold"].updates == 128
    assert choices["increment"].donor == "d1536"
    assert result.performance == {}


def test_replay_charges_early_exits_even_when_gain_exceeds_the_target(tmp_path, trajectories):
    result = evaluate(tmp_path, trajectories, design="standard")
    blend = [row for row in result.choices if row.method == "blend"]
    assert [(row.updates, row.met_target) for row in blend] == [(128, False), (512, True), (256, False)]
    assert blend[-1].measured_gaps == pytest.approx({"short": 0.0025, "full": 0.0, "gain": -0.0025})
    scores = result.performance
    assert scores["blend"].fraction_missing_target.value == pytest.approx(2 / 3)
    assert scores["blend"].fraction_saved.value == pytest.approx(1.25 / 3)
    assert scores["blend"].mean_excess_bpb.value == pytest.approx(0.004 / 3)
    assert scores["oracle"].fraction_saved.value == pytest.approx(0.5 / 3)
    assert scores["hold"].fraction_missing_target.value == 1.0


def test_second_decision_observes_256_and_omits_512(tmp_path, trajectories):
    replay = evaluate(tmp_path, trajectories, design="standard", origin=256)
    incremental = [row for row in replay.choices if row.method == "increment"]
    assert [(r.updates, r.met_target) for r in incremental] == [(256, False), (512, True), (256, False)]
    assert replay.performance["fixed_256"].fraction_missing_target.value == pytest.approx(2 / 3)
    assert replay.performance["fixed_512"].fraction_saved.value == 0.0
    (tmp_path / "cg169-p65-d2048-65x4-u512-a.jsonl").write_text("sealed")
    sealed = evaluate(tmp_path, trajectories, design="standard", recipient="d2048", origin=256)
    for row in sealed.choices:
        reference = next(r for r in replay.choices if r.method == row.method and r.width == row.width)
        assert row.forecast_gaps == reference.forecast_gaps
        assert row.selection_fraction == reference.selection_fraction
        assert 128 not in row.selection_fraction
        assert row.measured_gaps is None


def test_stopping_reruns_the_forecast_on_each_document_draw(tmp_path):
    panel, save = budget_panel(tmp_path)
    parent = PILOTS["d1536", "4"]
    child = next(run for run, start in CONTINUATIONS.items() if start == parent)
    save("d2048", "4", [8, 32, 64, 128], lambda *_: 0.05)
    save("d1536", "4", [8, 32, 64, 128], lambda *_: 0.03)
    # Pooled gain increases .0012. With replacement, dropping the long book
    # erases the improvement on 1/4 of draws and changes the recommendation.
    save("d1536", "4", [256, 512], lambda t, doc: 0.03 + 0.0032 * (doc.source == "book" and doc.uid == "3"), run=child)
    report = evaluate(tmp_path, panel, design="standard", recipient="d2048")
    row = next(r for r in report.choices if r.method == "blend")
    assert row.updates == 256
    assert 0.22 < row.selection_fraction[128] < 0.28
    assert row.selection_fraction[512] == 0.0
