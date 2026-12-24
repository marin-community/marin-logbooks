# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from .horizon import PILOT
from .testing_budget import budget_panel
from .triple_forecast import CP4_RUNS, RESUMES, RUNS, scorecard


def _run(size, arm, update):
    run = RUNS[size, arm]
    children = {parent: child for child, parent in RESUMES.items()}
    while update > int(PILOT.fullmatch(run)[4]):
        run = children[run]
    return run


def _table(tmp_path, corpus, **options):
    return {(r.axis, r.updates, r.quantity, r.metric): r for r in scorecard(tmp_path, corpus, **options)}


def test_rolling_ols_ignores_old_outlier_and_resamples_matched_document_effects(tmp_path):
    corpus, save = budget_panel(tmp_path)
    for arm, lift in (("4", 0), ("16", 0.002)):
        for update in (8, 32, 64, 128, 256, 512, 1024):

            def gain(t, doc, delta=lift):
                # The two document shocks cancel under byte pooling. Both arms
                # share the same shock on every resample.
                shock = 0.003 if doc.uid == "1" else -0.001
                return 0.2 + (0.004 + shock + delta) * math.log2(t)

            def short(t, _):
                return 1.25 + t / 10000 + (0.2 if t == 8 else 0)

            save("d1024", arm, [update], gain, short_bpb=short, run=_run("d1024", arm, update))
    rows = _table(tmp_path, corpus)
    assert rows["updates", None, "level", "4k"].trials == 8
    assert rows["updates", 128, "level", "4k"].methods["linear"].mae.value > 0.01
    for t in (256, 512, 1024):
        errors = rows["updates", t, "level", "4k"].methods
        assert errors["linear"].mae.value == pytest.approx(0, abs=1e-12)
        assert errors["hold"].mae.value == pytest.approx(t / 20000)
    absolute = rows["updates", None, "level", "gain"].methods
    assert absolute["log"].mae.high == pytest.approx(0, abs=1e-12)
    assert absolute["hold"].mae.value == pytest.approx(0.005)
    assert absolute["hold"].mae.low < absolute["hold"].mae.high
    effect = rows["updates", None, "contrast", "gain"].methods["log"].minus_hold
    assert (effect.low, effect.high) == pytest.approx((-0.002, -0.002))


def test_width_and_mean_change_need_three_smaller_runs_and_distinguish_anchors(tmp_path):
    corpus, save = budget_panel(tmp_path)
    for size, early, late in (("d768", 0, 1), ("d1024", 0, 1), ("d1536", 3, 7), ("d2048", 1, 3)):
        d = int(size[1:])
        for arm in ("4", "4g"):
            for update in (8, 32, 64, 128, 256, 512):
                if size == "d1536" and arm == "4g" and update == 512:
                    continue
                change = {256: early, 512: late}.get(update, 0) / 1000

                def gain(t, _, width=d, delta=change):
                    return 0.2 + width / 10000 + delta

                def short(t, _, width=d):
                    return 1 + 2 / math.sqrt(width)

                save(size, arm, [update], gain, short_bpb=short, run=_run(size, arm, update))
    rows = _table(tmp_path, corpus)
    assert rows["width", None, "level", "gain"].trials == 11
    assert rows["width", 512, "level", "gain"].trials == 1
    assert ("width", 512, "contrast", "gain") not in rows
    assert rows["width", 128, "level", "gain"].methods["linear"].mae.value == pytest.approx(0, abs=1e-12)
    assert rows["width", 128, "level", "4k"].methods["inverse_root"].mae.value == pytest.approx(0, abs=1e-12)
    assert rows["active", 128, "level", "gain"].methods["linear"].mae.value > 0.01
    fits = np.polyfit(np.log([768, 1024, 1536]), [0.001, 0.001, 0.007] + np.array([768, 1024, 1536]) / 10000, 1)
    error = abs(np.polyval(fits, np.log(2048)) - (0.003 + 2048 / 10000))
    for start, drift in ((128, 0.003), (256, 0.002)):
        scores = rows[f"transfer_{start}", 512, "level", "gain"].methods
        assert scores["transfer"].minus_hold.value == pytest.approx(-drift)
        assert scores["width_log"].minus_transfer.value == pytest.approx(error)


def test_optional_smallest_width_excludes_unmatched_parent_contrasts(tmp_path):
    corpus, save = budget_panel(tmp_path)
    for size in ("d512", "d768"):
        for arm in ("4", "4g", "16", "16g"):
            save(size, arm, (8, 32, 64, 128), lambda t, _: 0.2 + t / 10000)
    assert _table(tmp_path, corpus)["updates", 128, "level", "full"].trials == 4
    rows = _table(tmp_path, corpus, include_d512=True)
    assert rows["updates", 128, "level", "full"].trials == 8
    assert rows["updates", 128, "contrast", "full"].trials == 4


def test_matched_layout_uses_both_cp4_controls_through_512_and_preserves_primary_1024(tmp_path):
    corpus, save = budget_panel(tmp_path)
    steps = (8, 32, 64, 128, 256, 512)
    for arm in ("4", "16"):
        for t in (*steps, 1024):
            save("d1536", arm, [t], lambda *_: 0.2, run=_run("d1536", arm, t))
        lift = 0.002 if arm == "4" else 0.006
        save("d1536", f"{arm}cp4", steps, lambda t, _, d=lift: 0.2 + d * (t == 512), run=CP4_RUNS["d1536", arm])
    save("d1536", "4g", steps, lambda *_: 0.2, run=RUNS["d1536", "4g"])
    matched = _table(tmp_path, corpus, matched_cp4=True)
    primary = _table(tmp_path, corpus)
    assert matched["updates", 512, "contrast", "gain"].methods["hold"].mae.value == pytest.approx(0.003)
    assert ("updates", 1024, "level", "gain") not in matched
    assert primary["updates", 1024, "level", "gain"].trials == 2
    assert primary["updates", 512, "contrast", "gain"].methods["hold"].mae.value == 0
    # A missing CP4 result must not fall back to the available CP1 control.
    (tmp_path / "cg169-p65-d1536-65x4cp4-u8-a.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="65x4cp4-u8"):
        scorecard(tmp_path, corpus, matched_cp4=True)
    save("d1536", "4cp4", [8], lambda *_: 0.2, run=RUNS["d1536", "4"])
    with pytest.raises(ValueError, match="Unexpected primary pilot"):
        scorecard(tmp_path, corpus, matched_cp4=True)
