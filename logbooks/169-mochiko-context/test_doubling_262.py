# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from . import horizon_262
from .direct_262 import BUDGETS, DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .doubling_262 import fit
from .horizon_262 import GRID
from .long_books import HISTORY_GRID
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

SLOPES = {"d768": 1, "d1024": 3, "d1536": 5, "d2048": 7}


def _archive(root, recipient, origin, *, endpoint_shock=0.0):
    templates, panels = {}, {}
    for tag in GROUPS["cross"]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(size, t):
        run = DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]
        checkpoint = _checkpoint(f"grug/{run}", DIRECT_65K[size][1] + t)
        x = math.log2(t / 8)
        depth, gain = x, x * SLOPES[size]
        held = size == recipient and t > origin
        if size != recipient:
            # Early transients must influence fraction transfer only.
            gain += 100 if t < 8 else endpoint_shock if t == BUDGETS[size] else 0
        if held:
            depth = math.log2(origin / 16)
            slope = {"d1024": 1, "d1536": 2, "d2048": 3}[size]
            gain = SLOPES[size] * depth + slope * (x - depth)
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-{size}-262x16dir-u{t}-a.jsonl"
            with path.open("w") as output:
                for row in reversed(rows) if held else rows:
                    source = 1 if row["source"] == "book" else 3
                    title = 1 if row["uid"] == "a" else 3
                    cap = row["condition"]
                    trend = {"4k": depth, "16k": -2 * depth, "64k": depth / 4, "full": depth / 4 - gain}
                    shift = {"16k": 0.0002, "full": 0.00003}.get(cap, 0) if held else 0
                    loss = 0.75 + 0.0002 * source * title * trend.get(cap, 0) + shift
                    item = dict(
                        row,
                        bits=row["n_bytes"] * loss,
                        size=size,
                        stage="ctx262k",
                        checkpoint=checkpoint,
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                    )
                    output.write(json.dumps(item) + "\n")
        return path

    for donor, steps in GRID.items():
        if donor == recipient:
            break
        for step in steps:
            save(donor, step)
    for step in (origin // 4, origin // 2, origin):
        save(recipient, step)
    return panels, save


@pytest.mark.parametrize(
    ("size", "origin", "slope"),
    [
        ("d1024", 16, 1),
        ("d1536", 32, 2),
        ("d1536", 128, 2),
        ("d2048", 32, 3),
        ("d2048", 128, 3),
        ("d2048", 256, 3),
        ("d2048", 512, 3),
        ("d2048", 1024, 3),
    ],
)
def test_shared_gain_and_flat_short_levels_are_frozen_and_verified_on_paired_draws(tmp_path, size, origin, slope):
    panels, save = _archive(tmp_path, size, origin)
    frozen = fit(tmp_path, panels, size, origin)
    endpoint = BUDGETS[size]
    save(size, endpoint)
    checked = fit(tmp_path, panels, size, origin, (endpoint,))
    assert json.dumps(asdict(frozen)["forecast"], allow_nan=False) == json.dumps(asdict(checked)["forecast"])
    for source, factor in (("book", 1), ("code", 3), ("book_code", 2)):
        # Byte weights are 1:3, but the two domains get equal weight.
        unit = 0.0002 * 2.5 * factor
        forecast = frozen.forecast[source]
        assert forecast.shared["G64"].value == pytest.approx(slope * unit)
        assert set(forecast.targets) == {t for t in GRID[size] if t > origin}
        assert set(checked.verification[source]) == {endpoint}
        for t, predictions in forecast.targets.items():
            expected = unit * (SLOPES[size] * math.log2(origin / 16) + slope * math.log2(2 * t / origin))
            primary = predictions["primary"]
            assert primary["G64"].value == pytest.approx(expected)
            for k in ("4k", "16k", "64k"):
                assert primary[k] == predictions["mean"][k]
            for method in predictions.values():
                assert method["G64"].value == pytest.approx(method["64k"].value - method["full"].value)
            assert predictions["log"]["G64"].value == pytest.approx(SLOPES[size] * unit * math.log2(t / 8))
            assert predictions["common"]["4k"].value == pytest.approx(0.75 + unit * math.log2(t / 8))
        # The title effect cancels on every paired draw. Only the held shifts remain.
        errors = checked.verification[source][endpoint].methods["primary"]
        assert errors.error["G64"].value == pytest.approx(0.00003)
        assert errors.error["16k"].value == pytest.approx(-0.0002)
        worst = errors.max_error
        assert (worst.low, worst.value, worst.high) == pytest.approx((0.0002,) * 3, abs=1e-14)
        assert errors.minus_hold.high < 0
        assert errors.absolute_minus_hold["16k"].high < 0


def test_curved_donors_fit_each_irregular_endpoint_once_and_reproduce_horizon_controls(tmp_path):
    panels, _ = _archive(tmp_path, "d2048", 32, endpoint_shock=4)
    result = fit(tmp_path, panels, "d2048", 32)
    aggregate = result.forecast["book_code"]
    slopes = []
    for donor in ("d768", "d1024", "d1536"):
        x = np.log2([t / 8 for t in GRID[donor] if t >= 8])
        y = x * SLOPES[donor]
        y[-1] += 4
        slope = np.polyfit(x, y, 1)[0] * 0.001
        slopes.append(slope)
        assert aggregate.slopes[donor]["G64"].value == pytest.approx(slope)
    assert aggregate.shared["G64"].value == pytest.approx(np.mean(slopes))
    for row in horizon_262.fit(tmp_path, panels, "d2048", 32):
        if row.method in ("fraction", "blend", "hold"):
            for metric, expected in row.forecast.items():
                observed = aggregate.targets[row.target][row.method][metric]
                assert (observed.value, observed.low, observed.high) == pytest.approx(
                    (expected.value, expected.low, expected.high), abs=1e-14
                )


def test_only_requested_outcomes_are_opened_and_direct_lineage_is_required(tmp_path):
    panels, save = _archive(tmp_path, "d2048", 128)
    save("d2048", 256)
    path = save("d2048", 512)
    path.write_text(path.read_text().replace(DIRECT_END, STAGED_END))
    result = fit(tmp_path, panels, "d2048", 128, (256,))
    assert set(result.verification["book_code"]) == {256}
    with pytest.raises(ValueError, match="checkpoint"):
        fit(tmp_path, panels, "d2048", 128, (512,))
