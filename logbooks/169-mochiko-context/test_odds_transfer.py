# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .long_transfer import EXTENSIONS
from .normalized_transfer import RUNS
from .odds_transfer import PILOTS, fit
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}
type Pilots = tuple[tuple[Panel, Panel, Panel], Callable[..., Path]]


@pytest.fixture
def pilots(tmp_path) -> Pilots:
    templates = {}
    panels = []
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, w, t, *, short=0.0, full=0.0):
        name = RUNS[size] if w == 16 else PILOTS[size, w]
        if (size, w, t) == ("d1536", 16, 1024):
            name = EXTENSIONS[size]
        for tag, rows in templates.items():
            conditional = tag != "p65" and size == "d2048" and w == 16 and t != 1024
            stem = tag if tag == "p65" else ("cond" if conditional else "l") + tag
            suffix = "tok" if conditional else "a"
            arm = "16a" if w == "anchored" else f"{w}g"
            path = tmp_path / f"cg169-{stem}-{size}-65x{arm}d4k-u{t}-{suffix}.jsonl"
            with path.open("w") as out:
                for row in reversed(rows) if w == 16 else rows:
                    n = row["n_bytes"]
                    code = row["source"] == "code"
                    base = 1 + t / 10000 + 0.03 * (n == 3) + 0.1 * code
                    delta = short if row["condition"] == "4k" else full
                    bits = n * (base + delta * (2 if code else 1) * (1.3 if n == 1 else 0.9))
                    item = dict(
                        row,
                        size=size,
                        stage="ctx65k",
                        checkpoint=f"root/grug/{name}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}",
                        qk=1.3 if w == "anchored" else 1.48,
                        log_scaling_n_floor=4608 if w == "anchored" else 16384,
                        log_scaling_alpha=0.17105210486051683 if w == "anchored" else 0.2,
                        log_scaling_power=1.0,
                        bits=bits,
                        token_bits=[bits],
                    )
                    if conditional:
                        item.update(tokenizer_revision=TOKENIZER_REVISION, conditional={"delta_bits": {"primary": 999}})
                    out.write(json.dumps(item) + "\n")
        return path

    for size, steps, slope, kink in (
        ("d768", (8, 32, 64, 128, 256), 0.001, 32),
        ("d1024", (8, 32, 64, 128, 256, 384), 0.003, 64),
    ):
        for t in steps:
            save(size, 16, t)
            save(size, 8, t, full=-0.001)
            save(size, 4, t, full=-slope * max(0, math.log2(t / kink)))
    development, books, code = panels
    return (development, books, code), save


def test_predict_before_opening_outcomes_then_measure_paired_regret(tmp_path, pilots: Pilots):
    panels, save = pilots
    for t in (128, 256, 512, 768):
        save("d1536", 4, t).write_text("sealed")
    blind = list(fit(tmp_path, *panels, "d1536"))
    assert all(row.optimal_weight is None and not row.actual for row in blind)
    # Each donor spans its own pair of saves. An exact shared document
    # effect cancels on every paired draw despite unequal byte lengths.
    a = 0.001 * math.log2(512 * 11420 / 90767 / 32)
    b = 0.003 * math.log2(512 * 30552 / 90767 / 64)
    mean = (a + b) / 2
    save("d1536", 16, 512)
    save("d1536", 8, 512, full=-0.003)
    save("d1536", 4, 512, full=-mean)
    checked = list(fit(tmp_path, *panels, "d1536", verify=(512,)))
    assert [r.forecasts["fraction"].delta for r in blind] == [r.forecasts["fraction"].delta for r in checked]
    assert {r.target for r in checked if r.actual} == {512}
    rows = {(r.domain, r.target): r for r in checked if r.panel == "fresh"}
    assert rows["book", 128].decisions["raw"].weight == 4
    assert rows["book", 128].decisions["fraction"].weight == 8
    assert rows["book", 128].decisions["zero"].weight == 16
    pooled = rows["book_code", 512]
    assert "raw" not in pooled.forecasts
    assert rows["book", 512].forecasts["fraction_nearest"].delta[4]["full"] == pytest.approx(-b)
    estimate = pooled.forecasts["fraction"]
    assert estimate.delta[4] == pytest.approx({"4k": 0, "full": -1.5 * mean, "G4": 1.5 * mean})
    assert estimate.max_absolute_error[4].high < 1e-12
    assert estimate.minus_zero_max_error[4].high < 0
    assert pooled.optimal_weight == 8
    assert pooled.decisions["fraction"].weight == 4
    assert pooled.decisions["fraction"].regret == pytest.approx(1.5 * (0.003 - mean))
    assert pooled.decisions["fixed_8"].regret == 0
    assert pooled.decisions["fixed_16"].regret == pytest.approx(0.0045)
    assert rows["code", 768].forecasts["fraction"].donor_updates["d1024"] > 256


def test_d2048_single_arm_keeps_both_forecasts_and_withholds_oracle(tmp_path, pilots: Pilots):
    panels, save = pilots
    for t in (128, 256, 512, 768, 1024):
        for w in (4, 8, 16):
            save("d1536", w, t, full=-0.002 if w != 16 else 0.0)
    for t in (512, 1024, 1850, 2048):
        save("d2048", 16, t)
        save("d2048", 8, t, full=-0.001)
        save("d2048", 4, t).write_text("sealed")
    partial = list(fit(tmp_path, *panels, "d2048", verify=(512, 1024, 1850, 2048), verify_arm=8))
    for row in partial:
        assert set(row.actual) == {8}
        assert set(row.forecasts["fraction"].delta) == {4, 8}
        assert row.optimal_weight is None
        assert row.decisions["fixed_8"].feasible
        assert row.decisions["fixed_8"].regret is None
        assert row.decisions["fraction_nearest"].weight == 8
    late = next(r for r in partial if r.domain == "book" and r.panel == "fresh" and r.target == 2048)
    assert late.actual[8]["G4"].value == pytest.approx(0.001)
    assert late.forecasts["fraction"].donor_updates == pytest.approx(
        {"d768": 2048 * 11420 / 220788, "d1024": 2048 * 30552 / 220788, "d1536": 2048 * 90767 / 220788}
    )
    assert "raw" not in late.forecasts
    assert late.decisions["fraction"].feasible is None


@pytest.mark.parametrize("short", [0.001, -0.004])
def test_guard_failure_is_separate_from_signed_loss_gap(tmp_path, pilots: Pilots, short):
    panels, save = pilots
    save("d1536", 16, 128)
    save("d1536", 4, 128, full=-0.001)
    save("d1536", 8, 128, short=short, full=-0.003)
    rows = list(fit(tmp_path, *panels, "d1536", targets=(128,), verify=(128,)))
    assert all(r.optimal_weight == 4 for r in rows)
    for row in rows:
        decision = row.decisions["fraction"]
        assert not decision.feasible
        assert decision.regret is None
        assert decision.signed_full_gap.high < 0


def test_first_donor_never_extrapolates_before_its_earliest_save(tmp_path, pilots: Pilots):
    panels, _ = pilots
    results = fit(tmp_path, *panels, "d1024", targets=(8, 32), verify=(32,))
    rows = {r.target: r for r in results if r.domain == "book_code" and r.panel == "fresh"}
    assert set(rows[8].forecasts) == {"raw", "zero"}
    assert rows[32].forecasts["fraction"].donor_updates == pytest.approx({"d768": 32 * 11420 / 30552})
    assert rows[32].optimal_weight == 8


@pytest.mark.parametrize(
    ("old", "new"),
    [("286a4a74", "00000000"), ('"log_scaling_n_floor": 16384', '"log_scaling_n_floor": 4096')],
)
def test_verification_checks_exact_pilot_and_attention(tmp_path, pilots: Pilots, old, new):
    panels, save = pilots
    save("d1536", 16, 256)
    path = save("d1536", 4, 256)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match="Unexpected direct pilot"):
        list(fit(tmp_path, *panels, "d1536", targets=(256,), verify=(256,), verify_arm=4))


def test_above_transfer_is_blind_and_reuses_16x_control_through_d1536_extension(tmp_path, pilots: Pilots):
    panels, save = pilots
    for size, steps in (
        ("d768", (8, 32, 64, 128, 256)),
        ("d1024", (8, 32, 64, 128, 256, 384)),
        ("d1536", (128, 256, 512, 768, 1024)),
    ):
        for t in steps:
            if size == "d1536":
                save(size, 16, t)
            save(size, 32, t, full=-0.001 * math.log2(t / 8))
    for t in (512, 1024):
        save("d2048", 32, t).write_text("sealed")
    blind = list(fit(tmp_path, *panels, "d2048", above=True))
    assert {r.target for r in blind} == {512, 1024}
    assert all(not r.actual and r.optimal_weight is None for r in blind)

    for t in (512, 1024):
        save("d2048", 16, t)
        save("d2048", 32, t, full=0 if t == 512 else -0.002)
    revealed = list(fit(tmp_path, *panels, "d2048", above=True, verify=(512, 1024), verify_arm=32))
    for before, after in zip(blind, revealed, strict=True):
        assert {k: f.delta for k, f in before.forecasts.items()} == {k: f.delta for k, f in after.forecasts.items()}
        assert set(after.actual) == {32}
        assert after.decisions["zero"].selection_fraction == {16: 1.0, 32: 0.0}
        assert after.optimal_weight == (16 if after.target == 512 else 32)
    last = next(r for r in revealed if r.panel == "fresh" and r.domain == "book_code" and r.target == 1024)
    mean = sum(math.log2(1024 * HANDOFF[size] / HANDOFF["d2048"] / 8) for size in ("d768", "d1024", "d1536")) / 3
    assert last.forecasts["fraction"].delta[32]["full"] == pytest.approx(-0.0015 * mean)
    assert last.forecasts["raw"].donor_updates == {"d1536": 1024}
    assert last.forecasts["raw"].delta[32]["G4"] == pytest.approx(0.0015 * 7)
    assert last.decisions["fraction"].weight == 32
    assert last.decisions["fixed_32"].regret == 0
    assert last.decisions["fixed_16"].regret == pytest.approx(0.003)
    assert last.decisions["zero"].regret == last.decisions["fixed_16"].regret


def test_above_tied_predictions_stay_at_16x_and_guard_rejects_short_cost(tmp_path, pilots: Pilots):
    panels, save = pilots
    save("d768", 32, 8)
    save("d1024", 32, 8, short=0.001, full=-0.002)
    rows = list(fit(tmp_path, *panels, "d1024", above=True, targets=(8,), verify=(8,)))
    for row in rows:
        assert row.decisions["raw"].selection_fraction == {16: 1.0, 32: 0.0}
        assert row.optimal_weight == row.decisions["raw"].weight == 16
        assert row.decisions["fixed_32"].feasible is False
        assert row.decisions["fixed_32"].regret is None
        assert row.decisions["fixed_32"].signed_full_gap.high < 0

    with pytest.raises(ValueError, match="registered targets"):
        list(fit(tmp_path, *panels, "d2048", above=True, targets=(1850,)))
    with pytest.raises(ValueError, match="verify-arm"):
        list(fit(tmp_path, *panels, "d1024", above=True, verify=(8,), verify_arm=8))


def test_anchored_predicts_before_opening_the_recipient_and_verifies_matching_donors(tmp_path, pilots: Pilots):
    panels, save = pilots
    for size, steps in (
        ("d768", (8, 32, 64, 128, 256)),
        ("d1024", (8, 32, 64, 128, 256, 384)),
        ("d1536", (128, 256, 512, 768, 1024)),
    ):
        for t in steps:
            if size == "d1536":
                save(size, 16, t)
            save(size, "anchored", t, short=-0.0002, full=-0.001 * math.log2(t / 8))
    # An unrequested treatment and an unavailable recipient cannot enter a blind forecast.
    save("d768", 8, 32).write_text("sealed")
    for t in (512, 1024, 1850, 2048):
        save("d2048", "anchored", t).write_text("sealed")
    blind = list(fit(tmp_path, *panels, "d2048", anchored=True))
    assert {r.target for r in blind} == {512, 1024, 1850, 2048}
    assert all(not r.actual and r.optimal_weight is None for r in blind)
    mean = sum(math.log2(2048 * HANDOFF[size] / HANDOFF["d2048"] / 8) for size in ("d768", "d1024", "d1536")) / 3
    for t in (1024, 2048):
        save("d2048", 16, t)
        save("d2048", "anchored", t, short=-0.0002, full=-0.001 * mean)
    checked = list(fit(tmp_path, *panels, "d2048", anchored=True, verify=(1024, 2048)))
    for before, after in zip(blind, checked, strict=True):
        assert {k: f.delta for k, f in before.forecasts.items()} == {k: f.delta for k, f in after.forecasts.items()}
        assert bool(after.actual) == (after.target in (1024, 2048))
    late = next(r for r in checked if r.domain == "book_code" and r.panel == "fresh" and r.target == 2048)
    forecast = late.forecasts["fraction"]
    assert forecast.delta["anchored"] == pytest.approx(
        {"4k": -0.0003, "full": -0.0015 * mean, "G4": 0.0015 * mean - 0.0003}
    )
    assert forecast.max_absolute_error["anchored"].high < 1e-12
    assert forecast.minus_zero_max_error["anchored"].high < 0
    assert late.decisions["zero"].selection_fraction == {"growing": 1.0, "anchored": 0.0}
    assert late.decisions["fraction"].weight == late.optimal_weight == "anchored"
    assert late.decisions["fixed_growing"].regret == pytest.approx(0.0015 * mean)


def test_first_sampling_donor_compares_observed_arms_without_extrapolation(tmp_path, pilots: Pilots):
    panels, save = pilots
    save("d768", 32, 64, short=-0.001, full=-0.002)
    rows = list(fit(tmp_path, *panels, "d768", above=True, verify=(64,)))
    pooled = next(row for row in rows if row.panel == "fresh" and row.domain == "book_code")
    assert pooled.actual[32]["G4"].value == pytest.approx(0.0015)
    assert pooled.optimal_weight == 32
    assert "fraction" not in pooled.forecasts
    with pytest.raises(ValueError, match="--verify"):
        list(fit(tmp_path, *panels, "d768", above=True, targets=(64, 128), verify=(64,)))


def test_first_anchored_donor_only_opens_verified_saves_and_checks_attention(tmp_path, pilots: Pilots):
    panels, save = pilots
    path = save("d768", "anchored", 128, short=0.001, full=-0.002)
    rows = list(fit(tmp_path, *panels, "d768", anchored=True, verify=(128,)))
    pooled = next(row for row in rows if row.panel == "fresh" and row.domain == "book_code")
    assert pooled.actual["anchored"]["G4"].value == pytest.approx(0.0045)
    assert pooled.optimal_weight == "growing"
    assert not pooled.decisions["fixed_anchored"].feasible
    path.write_text(path.read_text().replace("0.17105210486051683", "0.171052"))
    with pytest.raises(ValueError, match="Unexpected direct pilot"):
        list(fit(tmp_path, *panels, "d768", anchored=True, verify=(128,)))
    with pytest.raises(ValueError, match="--verify"):
        list(fit(tmp_path, *panels, "d768", anchored=True))
    with pytest.raises(ValueError, match="--above"):
        list(fit(tmp_path, *panels, "d1024", anchored=True, above=True))
