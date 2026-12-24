# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
from dataclasses import asdict

import pytest

from . import train
from .direct_262 import BUDGETS, DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .exposure import _clock
from .horizon import _checkpoint
from .horizon_262 import GRID, fit
from .long_books import HISTORY_GRID
from .repeat_262 import GROUPS, PANELS
from .testing_policy import ordinary_panel


@pytest.fixture
def archive(tmp_path):
    templates, panels = {}, {}
    for tag in GROUPS["cross"]:
        source = PANELS[tag][0]
        folder = tmp_path / tag
        folder.mkdir()
        unit = "é" if source == "code" else "x"
        caps = {cap: [1] for cap in HISTORY_GRID}
        path, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(size, step, *, age=None, perturb=False):
        run, start = train.DIRECT_65K[size]
        key = "65dir"
        if step:
            run = "grug/" + (DIRECT_END if size == "d2048" and step > 128 else PILOTS[size])
            key = f"262x16dir-u{step}"
        if age is None:
            age = 8 + math.log(step / BUDGETS[size]) if step else 0.0
        for tag, rows in templates.items():
            path = tmp_path / f"cg169-{tag}-{size}-{key}-a.jsonl"
            with path.open("w") as out:
                for row in reversed(rows) if step else rows:
                    domain = 3 if row["source"] == "code" else 1
                    title = 1 if row["uid"] == "a" else 3
                    cap = row["condition"]
                    slope = {"4k": 1, "16k": 2, "64k": 3, "full": 4}.get(cap, 1)
                    shock = {"16k": 0.007, "full": 0.001}.get(cap, 0) if perturb else 0
                    bpb = 0.92 + 8 / BUDGETS[size] - 0.0005 * domain * title * slope * age + shock
                    item = dict(
                        row,
                        bits=row["n_bytes"] * bpb,
                        checkpoint=f"{train.PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + step}",
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                    )
                    out.write(json.dumps(item) + "\n")
        return path

    return panels, save


def test_parent_freeze_and_partial_verification_pool_bytes_and_pair_errors(tmp_path, archive):
    panels, save = archive
    for step in (0, *GRID["d768"]):
        save("d768", step)
    save("d1024", 0)
    frozen = list(fit(tmp_path, panels, "d1024", 0))
    assert {row.target for row in frozen} == set(GRID["d1024"])
    assert all(row.method not in ("fraction", "nearest") for row in frozen if row.target == 2)
    assert all(row.actual is None and row.method != "blend" for row in frozen)
    save("d1024", 64, perturb=True)
    checked = list(fit(tmp_path, panels, "d1024", 0, (64,)))
    assert [row.forecast for row in checked] == [row.forecast for row in frozen]
    selected = next(r for r in checked if r.target == 64 and r.method == "fraction")
    assert selected.donors == {"d768": (0, 64 * 95 / 254)}
    # 3:1 byte weighting inside both sources gives a title factor of 2.5.
    # Equal domain weights give 2 even though code has twice as many bytes.
    expected = 0.0005 * 2.5 * 2 * (8 + math.log(64 / 254))
    assert selected.forecast["G64"].value == pytest.approx(expected)
    assert selected.forecast["G64"].low < expected < selected.forecast["G64"].high
    assert selected.error["16k"].value == pytest.approx(-0.007)
    assert selected.max_error.low == pytest.approx(0.007)
    assert selected.max_error.high == pytest.approx(0.007)
    assert selected.g64_absolute_error.value == pytest.approx(0.001)
    assert selected.g64_minus_hold.value == pytest.approx(0.001 - (expected - 0.001))
    json.dumps(asdict(selected), allow_nan=False)


@pytest.mark.parametrize(
    ("size", "origin"), [("d1024", 16), ("d1536", 32), ("d1536", 128), ("d2048", 128), ("d2048", 256), ("d2048", 1024)]
)
def test_local_inverse_root_and_blend_need_exactly_three_recipient_saves(tmp_path, archive, size, origin):
    panels, save = archive
    for donor in GRID:
        if donor == size:
            break
        for step in GRID[donor]:
            save(donor, step)
    end = BUDGETS[size]
    for step in (origin // 4, origin // 2, origin, end):
        save(size, step, age=10 / math.sqrt(step))
    rows = list(fit(tmp_path, panels, size, origin, (end,)))
    assert {r.target for r in rows} == {t for t in GRID[size] if t > origin}
    final = {r.method: r for r in rows if r.target == end}
    assert final["inverse_root"].max_error.high < 1e-13
    assert final["blend"].error["full"].value == pytest.approx(final["fraction"].error["full"].value / 2)
    assert "rate" not in final


def test_integrated_absolute_lr_matches_training_clock_and_truncates_support(tmp_path, archive):
    panels, save = archive
    # Compute independent normalized clocks using the earlier exposure reader,
    # then put them on the absolute MuonH scale before generating synthetic BPB.
    for size, grid in GRID.items():
        run = _checkpoint(save(size, grid[0]))
        clock = _clock(run, train.DIRECT_65K[size][1], list(grid))
        peak = train.ladder_schedule(train._extension_layout(size, train.LCE_262K, None).rung).optimizer.learning_rate
        for step in (8, 16, 32, 1024) if size == "d2048" else grid:
            path = save(size, step, age=10 + math.log(clock[step] * peak))
    predictions = list(fit(tmp_path, panels, "d2048", 32, (1024,)))
    rates = {r.target: r for r in predictions if r.method == "rate"}
    assert list(rates[256].donors) == ["d768", "d1024", "d1536"]
    assert list(rates[512].donors) == ["d1024", "d1536"]
    assert list(rates[1024].donors) == ["d1536"]
    assert rates[1024].max_error.high < 1e-13
    assert 1833 not in rates
    path.write_text(path.read_text().replace(DIRECT_END, STAGED_END))
    # A staged result at the same absolute step may neither enter the fit nor pass verification.
    assert list(fit(tmp_path, panels, "d2048", 32))
    with pytest.raises(ValueError, match="checkpoint"):
        list(fit(tmp_path, panels, "d2048", 32, (1024,)))


def test_top_width_primary_horizons_and_unsupported_donor_exclusion(tmp_path, archive):
    panels, save = archive
    for size in ("d768", "d1024", "d1536"):
        for step in (0, *GRID[size]):
            save(size, step)
    path = save("d2048", 0)
    rows = list(fit(tmp_path, panels, "d2048", 0))
    assert {r.target for r in rows if r.primary} == {64, 128, 256, 512, 1024, 1833}
    fractions = {r.target: r.donors for r in rows if r.method == "fraction"}
    assert 8 not in fractions
    assert list(fractions[16]) == ["d1024", "d1536"]
    assert fractions[1833] == {"d768": (0, 95), "d1024": (0, 254), "d1536": (0, 754)}
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(dict(row, n_tokens=2)) + "\n" for row in lines))
    with pytest.raises(ValueError, match="token counts"):
        list(fit(tmp_path, panels, "d2048", 0))


def test_one_project_is_excluded_only_after_validation_and_across_all_widths(tmp_path, archive):
    panels, save = archive
    for step in (0, *GRID["d768"]):
        save("d768", step)
    save("d1024", 0)
    path = save("d1024", 64)
    digest = hashlib.sha256((panels["project262"].sha256 + "b").encode()).hexdigest()
    args = tmp_path, panels, "d1024", 0, (64,)
    forecasts = fit(*args, exclude_overlap=digest)
    result = next(r for r in forecasts if r.method == "fraction" and r.target == 64)
    # Both sources contain UID b. The matching project alone drops out.
    assert result.actual["G64"].value == pytest.approx(0.0005 * (2.5 + 3) / 2 * (8 + math.log(64 / 254)))
    assert result.max_error.high < 1e-13
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(row) + "\n" for row in lines if row["uid"] != "b"))
    with pytest.raises(ValueError, match="Score sets differ"):
        list(fit(*args, exclude_overlap=digest))
