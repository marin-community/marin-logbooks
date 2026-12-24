# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import numpy as np
import pytest

from .chunk_boundary import HALF_CUT_PILOTS, LONG_CUT_PILOTS
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .half_cut import _ratio, fit
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _archive(root, size, window, group="cross"):
    panels, rows = {}, {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "q"
        folder = root / tag
        folder.mkdir()
        caps = {cap: [1] for cap in HISTORY_GRID}
        raw, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, rows[tag][0]["dataset_hash"])

    def save(stem, run, factor, *, short=0.0):
        endpoints = []
        for t in window:
            owner = DIRECT_END if stem == "dir" and size == "d2048" and t > 128 else run
            path = _checkpoint(f"grug/{owner}", DIRECT_65K[size][1] + t)
            endpoints.append(Endpoint(path, f"hash-{t}", "master_params"))
        identity = TemporalMean(tuple(endpoints)).metadata()
        for tag, docs in rows.items():
            path = root / f"cg169-{tag}-{size}-262x16{stem}mean-u{window[-1]}-a.jsonl"
            with path.open("w") as stream:
                for doc in reversed(docs) if stem == "longthree" else docs:
                    # Code a alone clips above 1. Its 65K-cut gain drops by .0018.
                    code, a = doc["source"] == "code", doc["uid"] == "a"
                    g64 = (0.01 if a else 0.05) if code else 0.04
                    base = {"64k": g64, "128k": 0.02 if code else 0.01}
                    full = (0.0009 if a else 0.0001) if code else 0.0003
                    change = {"4k": -0.003, "64k": -full if code else -0.00015, "full": full}
                    cap = doc["condition"]
                    loss = 0.8 + base.get(cap, 0) + factor * change.get(cap, 0)
                    if code and cap == "16k":
                        loss += short
                    row = dict(
                        doc,
                        **identity,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * doc["n_bytes"],
                    )
                    del row["token_bits"]
                    stream.write(json.dumps(row) + "\n")

    save("dir", PILOTS[size], 0)
    save("longthree", LONG_CUT_PILOTS[size], 1)
    return panels, save


@pytest.mark.parametrize("size,window", [("d768", (16, 32, 64, 95)), ("d2048", (32, 64, 128, 256))])
def test_frozen_mean_predicts_signed_penalties_and_paired_errors(tmp_path, size, window):
    panels, save = _archive(tmp_path, size, window)
    frozen = fit(tmp_path, panels, size)
    assert frozen.actual is None and not frozen.errors
    assert frozen.mean_window == window
    assert frozen.gain["book"].ratio.value == pytest.approx(0.25)
    assert frozen.gain["code"].ratio.value == pytest.approx(0.5)
    assert frozen.gain["code"].clipped_fraction == pytest.approx(0.25, abs=0.025)
    assert frozen.forecast["gain"].minus_full.delta["book_code"]["G64"].value == pytest.approx(-0.00020625)
    for key, factor in (("primary", 2 / 3), ("boundaries", 1 / 3), ("same", 1), ("zero", 0)):
        report = frozen.forecast[key]
        assert report.minus_full.delta["book_code"]["full"].value == pytest.approx(0.0003 * factor)
        assert report.worst_penalty["both_sources"].value == pytest.approx(0.0006 * factor)
        assert report.minus_full.noninferior["both_sources"].passed == (key != "same")

    save("halfcut4", HALF_CUT_PILOTS[size], 2 / 3)
    checked = fit(tmp_path, panels, size, verify=True)
    assert frozen.forecast == checked.forecast and frozen.gain == checked.gain
    assert checked.actual is not None
    assert checked.actual.minus_full.noninferior["both_sources"].pass_fraction == pytest.approx(0.75, abs=0.025)
    assert checked.actual.worst_penalty["code"].high == pytest.approx(0.0012)
    assert checked.errors["book_code"]["primary"].max_error.high < 1e-14
    assert checked.errors["code"]["zero"].signed["G64"].value == pytest.approx(0.0004)
    assert checked.errors["book"]["same"].primary_minus_method.value == pytest.approx(-0.001)
    json.dumps(asdict(checked), allow_nan=False)


def test_project_exclusion_pairs_128k_gain_with_the_remaining_project(tmp_path):
    panels, save = _archive(tmp_path, "d1024", (32, 64, 128, 254))
    save("halfcut4", HALF_CUT_PILOTS["d1024"], 1)
    skip = overlap_digest(panels["project262"].sha256, "a")
    result = fit(tmp_path, panels, "d1024", verify=True, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    assert result.gain["code"].ratio.low == pytest.approx(0.4)
    assert result.gain["code"].clipped_fraction == 0
    assert result.forecast["gain"].minus_full.delta["code"]["G64"].value == pytest.approx(-0.00008)
    assert result.actual is not None
    assert result.actual.minus_full.noninferior["both_sources"].pass_fraction == 1


def test_fresh_held_out_identity_and_short_loss_guard(tmp_path):
    panels, save = _archive(tmp_path, "d1536", (128, 256, 512, 754), "fresh")
    save("halfcut4", LONG_CUT_PILOTS["d1536"], 2 / 3)
    assert fit(tmp_path, panels, "d1536").actual is None
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, "d1536", verify=True)
    save("halfcut4", HALF_CUT_PILOTS["d1536"], 2 / 3, short=0.0009)
    checked = fit(tmp_path, panels, "d1536", verify=True)
    assert checked.actual is not None
    assert checked.actual.minus_full.noninferior["book_code"].passed
    assert not checked.actual.minus_full.noninferior["both_sources"].passed
    with pytest.raises(ValueError, match="project262"):
        fit(tmp_path, panels, "d1536", exclude_overlap="unused")


def test_gain_fraction_clips_each_resample_and_counts_nonpositive_denominators_separately():
    ratios, info = _ratio(np.array([3, -1, 1, -1, 2], dtype=float), np.array([2, 4, 0, -2, 4], dtype=float))
    np.testing.assert_array_equal(ratios, [1, 0, 0, 0, 0.5])
    assert info.clipped and info.clipped_fraction == 0.25
    assert not info.nonpositive_g64 and info.nonpositive_g64_fraction == 0.5
