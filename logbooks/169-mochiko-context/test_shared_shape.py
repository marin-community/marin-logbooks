# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import numpy as np
import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .long_transfer import EXTENSIONS, PREFIX, TARGETS, _path
from .normalized_transfer import CHILD, RUNS
from .shared_shape import fit, project
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}
SMALL = {"d768": (32, 64, 128, 256, 384), "d1024": (64, 128, 256, 384, 512, 768, 896, 1024)}


def _f(size, t, p, raw=False):
    ratio = 100 * t / HANDOFF["d1024" if raw else size]
    return math.log(ratio) if p == 0 else (1 - ratio ** (-p)) / p


def _oracle(curve, draw, recipient, recent, target, method):
    # Joint least squares in the original units, with explicit width dummy columns,
    # a separate intercept per level, and all three residuals measured directly.
    raw = method == "raw"
    powers = {"fixed_log": [0], "fixed_inverse_root": [0.5]}.get(method, np.arange(31) / 20)
    best = math.inf
    for p in powers:
        matrix, levels = [], []
        for size, steps in SMALL.items():
            weight = 1 / math.sqrt(len(steps))
            for t in steps:
                matrix.append(weight * np.array([size == "d768", size == "d1024", _f(size, t, p, raw)]))
                levels.append(weight * curve[size, t][draw, :2])
        coefs = np.linalg.lstsq(matrix, levels, rcond=None)[0]
        residual = np.asarray(matrix) @ coefs - levels
        loss = (residual**2).sum() + (np.diff(residual, axis=1) ** 2).sum()
        if loss < best:
            best, power, slope = loss, p, coefs[-1]
    predictions = [
        curve[recipient, t][draw, :2] + slope * (_f(recipient, target, power, raw) - _f(recipient, t, power, raw))
        for t in (recent[-1:] if method == "shared_last" else recent)
    ]
    short, full = np.mean(predictions, axis=0)
    return power, slope, (short, full, short - full)


def test_per_draw_grid_and_equal_width_weighting_against_joint_dummy_variable_regression():
    rng = np.random.default_rng(169)
    recent = (384, 512, 768)
    curve = {}
    for i, (size, steps) in enumerate((SMALL | {"d1536": recent}).items()):
        for t in steps:
            y = 1.0 - 0.1 * i + rng.normal(0, 0.002, (17, 2))
            y += np.array([0.001, -0.002]) * _f(size, t, 0.35 + i / 2)
            curve[size, t] = np.column_stack([y, y[:, 0] - y[:, 1]])
    forecasts = project(curve, SMALL, "d1536", recent, (2048,))
    for method in ("shared", "shared_last", "fixed_log", "fixed_inverse_root", "raw"):
        result = forecasts[method]
        reference = [_oracle(curve, d, "d1536", recent, 2048, method) for d in range(17)]
        powers, slopes, predictions = zip(*reference, strict=True)
        assert result.p.value == powers[0]
        assert (result.p.low, result.p.high) == pytest.approx(np.quantile(powers[1:], (0.025, 0.975)))
        assert (result.b["4k"].value, result.b["full"].value) == pytest.approx(slopes[0], abs=1e-13)
        np.testing.assert_allclose(result.levels[:, 0], predictions, atol=1e-13, rtol=0)


def _panels(root, recipient, origin, target):
    donors = dict(SMALL)
    if recipient == "d2048":
        donors["d1536"] = (*PREFIX["d1536"][1:], *TARGETS["d1536"])
    prefix = (*PREFIX[recipient], *(t for t in TARGETS[recipient] if t <= origin))
    inputs = []
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = root / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        inputs.append(Panel(corpus, rows[0]["dataset_hash"]))
        for size, steps in (donors | {recipient: (*prefix, target)}).items():
            for t in steps:
                run = RUNS[size]
                if size == "d2048" and t > 2048:
                    run = CHILD if t <= 4096 else EXTENSIONS[size]
                elif size != "d2048" and t > 768:
                    run = EXTENSIONS[size]
                path = _path(root, tag, size, t)
                with path.open("w") as output:
                    for row in reversed(rows) if t >= origin else rows:
                        n, code = row["n_bytes"], row["source"] == "code"
                        # The latest three residuals are (0, 0, .003). The fourth
                        # observation follows their mean. Earlier residuals are large.
                        shift = 0
                        if size == recipient:
                            shift = 0.1 if t < prefix[-3] else {origin: 0.003, target: 0.001}.get(t, 0)
                        scale = (1 + code) * (1.3 if n == 1 else 0.9)
                        short = row["condition"] == "4k"
                        base = 1 + int(size[1:]) / 10000 + 0.1 * short + 0.2 * (tag == "p65")
                        slope = 0.001 if short else -0.002
                        bits = n * (base + scale * (slope * _f(size, t, 0.75) + shift))
                        item = dict(
                            row,
                            size=size,
                            stage="ctx65k",
                            checkpoint=f"root/grug/{run}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                            bits=bits,
                        )
                        if path.name.endswith("-tok.jsonl"):
                            item.update(tokenizer_revision=TOKENIZER_REVISION, token_bits=[bits])
                        output.write(json.dumps(item) + "\n")
    return inputs


@pytest.mark.parametrize(
    ("size", "origin", "target"),
    [("d1536", None, 2560), ("d1536", 1280, 2048), ("d1536", 2048, 2304), ("d2048", None, 5120), ("d2048", 4608, 6144)],
)
def test_blind_and_verified_saves_only_use_latest_three_recipient_residuals(tmp_path, size, origin, target):
    at = origin or PREFIX[size][-1]
    panels = _panels(tmp_path, size, at, target)
    path = _path(tmp_path, "p65", size, target)
    hidden = path.read_bytes()
    path.write_text("sealed")
    blind = list(fit(tmp_path, *panels, size, origin=origin))
    assert all(row.actual is None for row in blind)
    path.write_bytes(hidden)
    checked = list(fit(tmp_path, *panels, size, origin=origin, verify=(target,)))
    assert [r.forecast for r in blind] == [r.forecast for r in checked]
    assert {r.target for r in checked if r.actual is not None} == {target}
    for panel in ("development", "fresh"):
        methods = {r.method: r for r in checked if r.panel == panel and r.domain == "book_code" and r.target == target}
        model = methods["shared"]
        assert model.p.value == 0.75
        assert model.a["4k"].value == pytest.approx(1.1015 + int(size[1:]) / 10000 + 0.2 * (panel == "development"))
        assert model.b["G4"].value == pytest.approx(0.0045)
        assert model.forecast["G4"] == pytest.approx(0.1 + 0.0045 * _f(size, target, 0.75))
        assert model.max_absolute_error < 1e-13
        for error in model.error.values():
            assert (error.low, error.high) == pytest.approx((0, 0), abs=1e-13)
        assert methods["shared_last"].error["full"].value == pytest.approx(0.003)
        assert methods["shared_last"].minus_shared_max_error.low > 0
        assert model.minus_hold_max_error.high < 0
