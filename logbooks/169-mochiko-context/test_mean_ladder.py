# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_ladder import _predict, fit
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

SAVES = {
    "d768": (1, 2, 4, 8, 16, 32, 64, 95),
    "d1024": (2, 4, 8, 16, 32, 64, 128, 254),
    "d1536": (4, 8, 16, 32, 64, 128, 256, 512, 754),
    "d2048": (8, 16, 32, 64, 128, 256, 512, 1024, 1833),
}


def _archive(root, group, recipient, origin):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        folder = root / tag
        folder.mkdir()
        source = PANELS[tag][0]
        unit = "q" if source == "book" else "é"
        caps = {cap: [1] for cap in HISTORY_GRID}
        raw, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        templates[tag] = [json.loads(s) for s in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(size, t, *, shock=0.0, changed=False, continuation=DIRECT_END):
        end = SAVES[size].index(t) + 1
        sources = []
        for u in SAVES[size][end - 4 : end]:
            pilot = continuation if size == "d2048" and u > 128 else PILOTS[size]
            path = _checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + u)
            digest = "changed" if changed and u == 64 else str(u)
            sources.append(Endpoint(path, digest, "master_params"))
        meta = TemporalMean(tuple(sources)).metadata()
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-{size}-262x16dirmean-u{t}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if size != recipient else rows:
                    scale = (1 if row["uid"] == "a" else 3) * (1 if row["source"] == "book" else 2)
                    slope = {"4k": 1, "16k": 2, "64k": 3, "full": -2}.get(row["condition"], 0)
                    base = 0.8 if size == recipient else 1.0
                    level = base + 0.0001 * scale * slope * math.log2(t)
                    if row["condition"] == "full":
                        level += shock
                    record = dict(
                        row,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=level * row["n_bytes"],
                        **meta,
                    )
                    del record["token_bits"]
                    stream.write(json.dumps(record) + "\n")

    for size, saves in SAVES.items():
        if size == recipient:
            break
        for t in saves[3:]:
            save(size, t)
    for t in (origin // 4, origin // 2, origin):
        save(recipient, t)
    return panels, save


@pytest.mark.parametrize(
    "group,size,origin,targets,verify",
    [
        ("cross", "d1024", 64, (128, 254), (128,)),
        ("fresh", "d1536", 128, (256, 512, 754), (256, 754)),
        ("cross", "d2048", 256, (512, 1024, 1833), (1833,)),
        ("fresh", "d2048", 1024, (1833,), (1833,)),
    ],
)
def test_three_means_forecast_all_horizons_without_unrequested_recipient_saves(
    tmp_path, group, size, origin, targets, verify
):
    panels, save = _archive(tmp_path, group, size, origin)
    args = tmp_path, panels, size, origin
    frozen = fit(*args)
    assert not frozen.verification
    assert tuple(frozen.checkpoints[size]) == (origin // 4, origin // 2, origin)
    assert tuple(frozen.forecast["book"]) == targets
    for t in verify:
        save(size, t, shock=0.0004)
    result = fit(*args, verify)
    json.dumps(asdict(result), allow_nan=False)
    assert result.forecast == frozen.forecast
    assert tuple(result.verification["book_code"]) == verify
    for target in targets:
        spans = result.support[target]
        assert all(int(s[1:]) < int(size[1:]) for s in spans)
        assert spans["d768"] == pytest.approx((origin * 95 / SAVES[size][-1], target * 95 / SAVES[size][-1]))
        # Paired byte weights in each source are 1:3. Code carries twice the
        # bytes, but gets the same weight as books in the pooled forecast.
        for source, weight in (("book", 1), ("code", 2), ("book_code", 1.5)):
            pred = result.forecast[source][target]
            unit = 0.0001 * 2.5 * weight
            assert pred["fraction"]["full"].value == pytest.approx(0.8 - 2 * unit * math.log2(target))
            assert pred["fraction"]["G64"].value == pytest.approx(5 * unit * math.log2(target))
            assert pred["hold"]["G64"].value < pred["inverse_root"]["G64"].value < pred["log"]["G64"].value
            for levels in pred.values():
                assert levels["G64"].value == pytest.approx(levels["64k"].value - levels["full"].value)
            if target in verify:
                error = result.verification[source][target].methods["fraction"]
                assert error.error["G64"].value == pytest.approx(0.0004)
                assert error.error["full"].value == pytest.approx(-0.0004)
                # The per-document residual cancels on every bootstrap draw.
                assert error.max_error.low == pytest.approx(0.0004, abs=1e-14)
                assert error.max_error.high == pytest.approx(0.0004, abs=1e-14)
                assert error.minus_hold.value < 0


def test_relative_rule_transfers_fractional_gain_then_recovers_full_from_predicted_64k():
    history = {t: np.array([[5, 4, 2, 1.5, 0.5]]) for t in (32, 64, 128)}
    donors = {
        "d768": {16: np.array([[4, 3, 1, 0.9, 0.1]]), 32: np.array([[5, 3.2, 1.25, 0.75, 0.5]])},
        "d1024": {32: np.array([[8, 7, 4, 3, 1]]), 64: np.array([[6, 8, 3.5, 3.15, 0.35]])},
    }
    spans = {"d768": (16.0, 32.0), "d1024": (32.0, 64.0)}
    pred = _predict(tuple(history), 256, history, donors, spans)
    # The donor gain fractions change by +.30 and -.15. The recipient's
    # predicted fraction is .325, evaluated at 2.125 rather than 2 BPB.
    np.testing.assert_allclose(pred["relative"][0], [5.5, 4.45, 2.125, 1.434375, 0.690625])
    np.testing.assert_allclose(pred["fraction"][0], [4.5, 4.6, 1.875, 1.5, 0.375])


def test_rejects_wrong_continuation_and_changed_shared_save_after_exclusion(tmp_path):
    panels, save = _archive(tmp_path, "cross", "d2048", 256)
    skip = overlap_digest(panels["project262"].sha256, "a")
    save("d2048", 1833, continuation=STAGED_END)
    args = tmp_path, panels, "d2048", 256
    frozen = fit(*args, exclude_overlap=skip)
    assert frozen.documents == {"book": 2, "code": 1}
    assert frozen.forecast["code"][512]["fraction"]["G64"].value == pytest.approx(0.0001 * 6 * 5 * 9)
    with pytest.raises(ValueError, match="four-save window"):
        fit(*args, (1833,), exclude_overlap=skip)
    save("d2048", 256, changed=True)
    with pytest.raises(ValueError, match="Changed checkpoint"):
        fit(*args)


def test_local_only_when_no_smaller_width_has_support(tmp_path):
    panels, _ = _archive(tmp_path, "fresh", "d768", 32)
    result = fit(tmp_path, panels, "d768", 32)
    assert set(result.forecast["book_code"][95]) == {"log", "inverse_root", "hold"}
    assert result.support == {64: {}, 95: {}}
    with pytest.raises(ValueError, match="distinct later means"):
        fit(tmp_path, panels, "d768", 32, (32,))
