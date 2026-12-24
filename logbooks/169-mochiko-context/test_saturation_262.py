# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from . import doubling_262
from .direct_262 import BUDGETS, DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .horizon_262 import GRID
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .saturation_262 import fit
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

OFFSETS = {"d768": 0.0, "d1024": 0.002, "d1536": 0.004}
CENTERS = {"d1024": 0.0, "d1536": 0.001, "d2048": 0.002}


def _archive(root, recipient, origin, *, signed=-0.004):
    templates, panels = {}, {}
    for tag in GROUPS["cross"]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {k: [1] for k in HISTORY_GRID}
        path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        templates[tag] = rows

    def save(size, t):
        run = DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]
        checkpoint = _checkpoint(f"grug/{run}", DIRECT_65K[size][1] + t)
        held = size == recipient and t > origin
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-{size}-262x16dir-u{t}-a.jsonl"
            with path.open("w") as output:
                for row in reversed(rows) if held else rows:
                    book = row["source"] == "book"
                    gain = (0.01 if book else 0.02) * (1 if row["uid"] == "a" else 3)
                    short = 0.8 if book else 0.4
                    if size == recipient:
                        # G64 approaches the pooled donor terminal with opposite domain offsets.
                        gain += CENTERS[size] + (0.003 if book else -0.003) + signed * math.sqrt(8 / t)
                    else:
                        x = math.log2(t / BUDGETS[size])
                        gain += OFFSETS[size] + (0.0001 + OFFSETS[size] / 10) * x
                        short += 0.0002 * x
                    loss = short - gain if row["condition"] == "full" else short
                    record = dict(
                        row,
                        size=size,
                        stage="ctx262k",
                        checkpoint=checkpoint,
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        bits=row["n_bytes"] * loss,
                    )
                    output.write(json.dumps(record) + "\n")
        return path

    for size in OFFSETS:
        if size == recipient:
            break
        for t in GRID[size]:
            save(size, t)
    for t in (origin // 4, origin // 2, origin):
        save(recipient, t)
    return panels, save


@pytest.mark.parametrize(
    ("size", "origin", "signed"),
    [("d1024", 32, -0.004), ("d1024", 128, 0.003), ("d1536", 128, -0.004), ("d2048", 128, -0.004)],
)
def test_signed_inverse_root_recovers_held_points_on_every_paired_draw(tmp_path, size, origin, signed):
    panels, save = _archive(tmp_path, size, origin, signed=signed)
    fit_args = tmp_path, panels, size, origin
    frozen = fit(*fit_args)
    # Per-domain byte weights 1:3 give book .025 and code .050, then equal source weights.
    limit = 0.0375 + CENTERS[size]
    assert frozen.asymptote.value == pytest.approx(limit)
    steps = tuple(t for t in GRID[size] if t > origin)
    for t in steps:
        save(size, t)
    checked = fit(*fit_args, steps)
    assert frozen.forecast == checked.forecast
    assert frozen.asymptote == checked.asymptote
    assert not frozen.verification["book_code"] and not frozen.scorecard["book_code"]
    for source, center in (("book", 0.028), ("code", 0.047), ("book_code", 0.0375)):
        for t, predictions in checked.forecast[source].targets.items():
            level = predictions["primary"]
            assert level["G64"].value == pytest.approx(center + CENTERS[size] + signed * math.sqrt(8 / t))
            assert level["G64"].value == pytest.approx(level["64k"].value - level["full"].value)
            card = checked.scorecard[source][str(t)]
            assert card.absolute["primary"].worst.high < 1e-14
            assert card.minus_hold.g64.high < 0
        overall = checked.scorecard[source]["average"]
        assert overall.absolute["primary"].g64.high < 1e-14
        assert overall.minus_doubling.g64.high < 0
        assert overall.minus_common.worst.high < 0
    json.dumps(asdict(checked), allow_nan=False)


def test_constant_slope_controls_reproduce_doubling_and_prior_scorecard(tmp_path):
    panels, save = _archive(tmp_path, "d1536", 32)
    targets = (64, 128, 754)
    for t in targets:
        save("d1536", t)
    args = tmp_path, panels, "d1536", 32, targets
    original, revised = doubling_262.fit(*args), fit(*args)
    for source, forecast in original.forecast.items():
        for t, records in forecast.targets.items():
            for control, name in (("primary", "doubling"), ("hold", "hold"), ("common", "common")):
                actual = revised.forecast[source].targets[t][name]
                for metric, estimate in records[control].items():
                    assert asdict(actual[metric]) == pytest.approx(asdict(estimate), abs=1e-14)
        for t in targets:
            old = original.verification[source][t].methods["primary"].max_error.value
            assert revised.scorecard[source][str(t)].absolute["doubling"].worst.value == pytest.approx(old)
        mean_error = sum(original.verification[source][t].methods["primary"].max_error.value for t in targets) / 3
        assert revised.scorecard[source]["average"].absolute["doubling"].worst.value == pytest.approx(mean_error)


def test_verification_is_limited_to_requested_direct_saves_with_optional_exclusion(tmp_path):
    panels, save = _archive(tmp_path, "d2048", 128)
    skip = overlap_digest(panels["project262"].sha256, "b")
    args = tmp_path, panels, "d2048", 128
    frozen = fit(*args, exclude_overlap=skip)
    assert frozen.asymptote.value == pytest.approx((0.025 + 0.02) / 2 + 0.002)
    save("d2048", 256)
    path = save("d2048", 512)
    path.write_text(path.read_text().replace(DIRECT_END, STAGED_END))
    checked = fit(*args, (256,), exclude_overlap=skip)
    assert checked.forecast == frozen.forecast
    assert set(checked.verification["book_code"]) == {256}
    assert set(checked.forecast["book_code"].targets) == {256, 512, 1024, 1833}
    with pytest.raises(ValueError, match="checkpoint"):
        fit(*args, (512,), exclude_overlap=skip)
    with pytest.raises(ValueError, match="distinct later"):
        fit(*args, (128,))
