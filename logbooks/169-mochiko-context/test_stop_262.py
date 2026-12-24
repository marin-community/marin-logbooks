# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .direct_262 import BUDGETS, DIRECT_END, PILOTS
from .direct_transfer import Panel
from .horizon_262 import GRID
from .long_books import HISTORY_GRID
from .repeat_262 import GROUPS, PANELS
from .stop_262 import _checks, _choice, fit
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX


@pytest.fixture
def archive(tmp_path):
    panels, templates = {}, {}
    for group in ("cross", "fresh"):
        panels[group] = {}
        for tag in GROUPS[group]:
            source = PANELS[tag][0]
            directory = tmp_path / tag
            directory.mkdir()
            unit = "x" if source == "book" else "é"
            caps = {cap: [1] for cap in HISTORY_GRID}
            path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                del row["token_bits"]
            templates[tag] = rows
            panels[group][tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(size, step, *, group="cross"):
        run = DIRECT_END if size == "d2048" and step > 128 else PILOTS[size]
        checkpoint = f"{PUBLISHED_PREFIX}/grug/{run}/2026.12.23/checkpoints/step-{DIRECT_65K[size][1] + step}"
        for tag in GROUPS[group]:
            code = PANELS[tag][0] == "code"
            path = tmp_path / f"cg169-{tag}-{size}-262x16dir-u{step}-a.jsonl"
            with path.open("w") as out:
                for row in templates[tag]:
                    # The recipient is initially flat. Donors have an exactly
                    # transferable log-step effect, stronger on projects.
                    slope = 0.00045 if code else 0.0001
                    shift = -slope * math.log2(step / BUDGETS[size])
                    if size == "d2048":
                        shift = -(0.00024 if code else 0.0001) * max(0, math.log2(step / 128))
                    loss = 0.7
                    if row["condition"] == "full":
                        loss += shift * (1.3 if row["uid"] == "a" else 0.9)
                    if group == "fresh" and code and step == 512 and row["condition"] == "16k":
                        loss += 0.0008
                    sample = dict(
                        row,
                        bits=loss * row["n_bytes"],
                        checkpoint=checkpoint,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                    )
                    out.write(json.dumps(sample) + "\n")

    for donor in ("d768", "d1024", "d1536"):
        for step in GRID[donor]:
            save(donor, step)
    return panels, save


def test_joint_stop_is_blind_and_fixed_across_verification_and_partial_fresh_panel(tmp_path, archive):
    panels, save = archive
    for t in (32, 64, 128):
        save("d2048", t)
    frozen = fit(tmp_path, panels["cross"])
    decisions = {m: f.choice.stop for m, f in frozen.forecasts.items()}
    assert decisions == {"blend": 512, "fraction": 1024, "inverse_root": 128}
    primary = frozen.forecasts["blend"]
    assert primary.choice.token_ratio == pytest.approx(1833 / 512)
    assert 0.72 < primary.choice.selection_fraction[512] < 0.78
    earlier = primary.stops[256]
    assert earlier.domains["book_code"].passed and not earlier.domains["code"].passed
    expected = 0.00045 * math.log2(1833 / 256) / 2
    assert earlier.domains["code"].difference["G64"].value == pytest.approx(-expected)
    assert earlier.worst_penalty.value == pytest.approx(expected)

    for t in (256, 512, 1024, 1833):
        save("d2048", t)
    checked = fit(tmp_path, panels["cross"], verify=True)
    assert checked.forecasts == frozen.forecasts
    assert checked.cross.oracle.stop == 512
    fixed = checked.cross.fixed["blend"]
    assert 0.72 < fixed.pass_fraction < 0.78
    assert fixed.reselected_pass_fraction == 1
    assert fixed.fraction_saved == pytest.approx(1 - 512 / 1833)
    assert checked.cross.fixed["inverse_root"].token_ratio is None

    # The fresh panel has no donors, no early fit and no unchosen 256 save.
    for t in (128, 512, 1024, 1833):
        save("d2048", t, group="fresh")
    repeated = fit(tmp_path, panels["cross"], verify=True, fresh=panels["fresh"])
    assert repeated.cross == checked.cross and repeated.forecasts == frozen.forecasts
    assert repeated.fresh.oracle is None
    assert repeated.fresh.observed[512].domains["book_code"].passed
    assert repeated.fresh.fixed["blend"].stop == 512
    assert not repeated.fresh.fixed["blend"].passed
    assert repeated.fresh.fixed["blend"].fraction_saved is None
    assert repeated.fresh.fixed["fraction"].passed
    assert repeated.fresh.fixed["fraction"].reselected_pass_fraction is None
    json.dumps(asdict(repeated), allow_nan=False)


def test_32_origin_charges_all_three_saves_and_needs_no_64_or_later_outcomes(tmp_path, archive):
    panels, save = archive
    for step in (8, 16, 32):
        save("d2048", step)
    frozen = fit(tmp_path, panels["cross"], 32)
    inverse = frozen.forecasts["inverse_root"]
    assert inverse.choice.stop == 32 and inverse.choice.token_ratio == 1833 / 32
    assert tuple(inverse.stops) == (32, 64, 128, 256, 512, 1024, 1833)
    assert frozen.forecasts["blend"].choice.stop == 512
    with pytest.raises(ValueError, match="--verify"):
        fit(tmp_path, panels["cross"], 32, fresh=panels["fresh"])


def test_each_of_five_one_sided_limits_can_independently_force_the_endpoint():
    steps = (32, 64, 128, 256, 512, 1833)
    # Each row violates exactly one limit, with G64 equal to 64K minus full.
    code = (
        np.array(
            [
                [6, 0, 0, 0, 0],
                [0, 6, 0, 0, 0],
                [0, 0, 6, 0, 6],
                [0, 0, 2, 6, -4],
                [0, 0, -4, 2, -6],
                [0, 0, 0, 0, 0],
            ]
        )
        * 0.0001
    )
    grid = np.stack([code] * 3)
    reports, passed = _checks(steps, {"book": np.zeros_like(grid), "code": grid})
    assert all(r.domains["book_code"].passed for r in reports.values())
    choice = _choice(steps, passed)
    assert choice.stop == 1833 and choice.fraction_saved == 0
