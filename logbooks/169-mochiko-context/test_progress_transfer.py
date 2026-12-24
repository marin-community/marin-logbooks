# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .direct_262 import PILOTS as DIRECT_PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .progress_recipes import PILOTS, WINDOWS
from .progress_transfer import ARMS, _forecast, fit
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _change(row, size, arm, fresh):
    code = row["source"] == "code"
    first = row["uid"] == "a"
    if arm == "odds8":
        scale = {"d768": 1, "d1024": 2, "d1536": 1.5, "d2048": 1.5}[size]
        full = -0.0002 if fresh else -scale * (0.0004 if first else 0.0008)
        return {"full": full, "4k": 0.0012 if code and first else 0.0}
    if arm == "odds32":
        return {"full": -0.002, "64k": -0.0022 if code else 0.0}
    if arm == "global15":
        return {"full": -0.0012 if fresh else -0.0003}
    if arm == "global20":
        return {"full": -0.0015, "16k": 0.0007 if code else 0.0}
    return {}


def _archive(root, raw=False):
    panels, templates = {}, {}
    for group in ("cross", "fresh"):
        panels[group] = {}
        for tag in GROUPS[group]:
            source = PANELS[tag][0]
            folder = root / tag
            folder.mkdir()
            unit = ("é" if source == "code" else "x") + group
            caps = {cap: [1] for cap in HISTORY_GRID}
            path, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
            templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
            panels[group][tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(size, arms=ARMS, group="cross"):
        for arm in arms:
            direct = (size, arm) == ("d2048", "ordinary")
            pilot = DIRECT_PILOTS[size] if direct else PILOTS[size, arm]
            stem = ("dir" if direct else f"progress{arm}") + ("" if raw else "mean")
            paths = [_checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + t) for t in WINDOWS[size]]
            identity = {"checkpoint": paths[-1]}
            if not raw:
                identity = TemporalMean(
                    tuple(Endpoint(p, f"hash-{i}", "master_params") for i, p in enumerate(paths))
                ).metadata()
            for tag in GROUPS[group]:
                path = root / f"cg169-{tag}-{size}-262x16{stem}-u{WINDOWS[size][-1]}-a.jsonl"
                with path.open("w") as stream:
                    rows = templates[tag]
                    for row in reversed(rows) if arm == "odds8" else rows:
                        shift = _change(row, size, arm, group == "fresh")
                        bits = row["n_bytes"] * (0.9 + shift.get(row["condition"], 0.0))
                        record = dict(
                            row,
                            **identity,
                            size=size,
                            stage="ctx262k",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1,
                            bits=bits,
                        )
                        del record["token_bits"]
                        stream.write(json.dumps(record) + "\n")

    return panels["cross"], panels["fresh"], save


@pytest.mark.parametrize(("size", "raw"), [("d1536", True), ("d2048", False)])
def test_transfer_is_sealed_against_incomplete_recipient_and_selection_repeats_per_draw(tmp_path, size, raw):
    cross, _, save = _archive(tmp_path, raw)
    for donor in ("d768", "d1024", "d1536"):
        if donor == size:
            break
        save(donor)
    frozen = fit(tmp_path, cross, size, raw=raw)
    primary = frozen.forecasts["primary"]
    assert primary.selected == primary.challenger == "odds8"
    assert frozen.forecasts["zero"].selected == "ordinary"
    # Book and code each pool bytes 1:3. The primary width multiplier is 1.5.
    assert primary.effects["odds8"].delta["book_code"]["full"].value == pytest.approx(-0.00105)
    assert primary.effects["odds8"].strong["both_sources"].passed
    # Global20 fails short only on code. Odds32 improves full but loses G64 there.
    assert not primary.effects["global20"].feasible["both_sources"].passed
    assert primary.effects["global20"].feasible["book_code"].passed
    assert not primary.effects["odds32"].feasible["code"].passed
    # Only two copies of project a breach the 4K limit.
    assert primary.selection_fraction["odds8"] == pytest.approx(0.75, abs=0.025)
    assert primary.selection_fraction["global15"] == pytest.approx(0.25, abs=0.025)
    if size == "d1536":
        trend = 1 + math.log(1536 / 768) / math.log(1024 / 768)
        assert frozen.forecasts["log_width"].effects["odds8"].delta["book"]["full"].value == pytest.approx(
            -trend * 0.0007
        )
        assert frozen.forecasts["nearest"].effects["odds8"].delta["book"]["full"].value == pytest.approx(-0.0014)

    save(size, ("ordinary", "odds8"))
    checked = fit(tmp_path, cross, size, ("odds8",), raw=raw)
    assert checked.forecasts == frozen.forecasts
    assert checked.optimal is None and not checked.regrets
    assert set(checked.actual) == {"ordinary", "odds8"}
    assert checked.errors["odds8"]["code"]["primary"].max_error.high < 1e-14
    json.dumps(asdict(checked), allow_nan=False)


def test_fresh_replicates_the_cross_choice_and_only_complete_grid_has_regret(tmp_path):
    cross, fresh, save = _archive(tmp_path)
    save("d768")
    skip = overlap_digest(cross["project262"].sha256, "a")
    frozen = fit(tmp_path, cross, "d1024", exclude_overlap=skip)
    assert frozen.forecasts["primary"].selection_fraction["odds8"] == 1
    assert "log_width" not in frozen.forecasts
    save("d1024", group="fresh")
    result = fit(tmp_path, cross, "d1024", ARMS[1:], fresh=fresh, exclude_overlap=skip)
    assert result.forecasts == frozen.forecasts
    assert result.documents["project262"] == 1 and result.documents["fresh262"] == 2
    assert result.forecasts["primary"].selected == "odds8"
    assert result.optimal == "global15"
    assert result.regrets["odds8"].regret == pytest.approx(0.001)
    assert result.regrets["global15"].regret == 0
    assert result.regrets["odds32"].regret is None
    assert result.regrets["odds32"].signed_full_gap.value < 0
    assert result.actual["odds8"].direction["both_sources"].passed
    assert not result.actual["odds8"].strong["both_sources"].passed


def test_d768_describes_only_verified_arms_and_rejects_wrong_mean(tmp_path):
    cross, _, save = _archive(tmp_path)
    save("d768", ("ordinary", "global15"))
    result = fit(tmp_path, cross, "d768", ("global15",))
    assert not result.forecasts and result.actual["global15"].direction["both_sources"].passed
    path = tmp_path / "cg169-project262-d768-262x16progressglobal15mean-u7-a.jsonl"
    path.write_bytes((tmp_path / "cg169-project262-d768-262x16progressordinarymean-u7-a.jsonl").read_bytes())
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, cross, "d768", ("global15",))


def test_challenger_minimizes_positive_violation_then_full_loss_when_ordinary_wins():
    effects = {a: np.zeros((2, 3, 5)) for a in ARMS}
    for i, arm in enumerate(ARMS[1:]):
        effects[arm][0, :, 0] = 0.0008 if i < 2 else 0.0006
        effects[arm][:, :, 3] = -(0.001 if i == 0 else i * 0.0002)
        effects[arm][:, :, 4] = -effects[arm][:, :, 3]
    result = _forecast(effects)
    assert result.selected == "ordinary" and result.challenger == "global20"
    effects["odds8"][:] = 0
    tied = _forecast(effects)
    assert tied.selected == "ordinary" and tied.challenger == "odds8"
    assert tied.effects["odds8"].feasible["both_sources"].passed
    assert not tied.effects["odds8"].direction["both_sources"].passed
