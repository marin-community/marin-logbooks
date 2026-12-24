# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from . import mean_ladder, rolling_262
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .horizon_262 import GRID
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .rolling_means import fit
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _archive(root, panel, through):
    panels = {}
    for tag in GROUPS[panel]:
        source = PANELS[tag][0]
        folder = root / tag
        folder.mkdir()
        caps = {cap: [1] for cap in HISTORY_GRID}
        unit = "x" if source == "book" else "é"
        path, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        for i, (size, grid) in enumerate(GRID.items(), 1):
            parent, start = DIRECT_65K[size]
            endpoints = []
            for t in (0, *grid):
                if size == "d2048" and t > through:
                    break
                pilot = DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]
                checkpoint = _checkpoint(f"grug/{pilot}", start + t) if t else _checkpoint(parent, start)
                if t:
                    endpoints.append(Endpoint(checkpoint, f"manifest-{t}", "master_params"))
                variants = {}
                if panel == "cross":
                    variants["65dir" if not t else f"262x16dir-u{t}"] = dict(checkpoint=checkpoint)
                if len(endpoints) >= 4:
                    variants[f"262x16dirmean-u{t}"] = TemporalMean(tuple(endpoints[-4:])).metadata()
                for label, meta in variants.items():
                    mean = "mean" in label
                    out = root / f"cg169-{tag}-{size}-{label}-a.jsonl"
                    with out.open("w") as stream:
                        for row in reversed(rows) if mean else rows:
                            scale = (1 if row["uid"] == "a" else 3) * (1 if source == "book" else 3)
                            slope = 0.00004 * i * scale + (0 if mean else 0.00012)
                            loss = 1 - (slope * math.log2(t) if row["condition"] == "full" and t else 0)
                            item = dict(
                                row,
                                **meta,
                                bits=row["n_bytes"] * loss,
                                size=size,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1,
                            )
                            del item["token_bits"]
                            stream.write(json.dumps(item) + "\n")
    return panels


def test_equal_width_replay_matches_raw_grid_and_pairs_document_errors(tmp_path):
    panels = _archive(tmp_path, "cross", 1024)
    result = fit(tmp_path, panels, 1024)
    json.dumps(asdict(result), allow_nan=False)
    raw = result.raw
    assert raw is not None
    assert [(w.prefix, w.target) for w in raw.windows] == [(w.prefix, w.target) for w in result.mean.windows]
    assert [w.target for w in result.mean.d768_windows] == [64, 95]
    assert set(result.mean.by_width["d768"]) == {"hold", "log", "inverse_root"}
    assert result.mean.summary["doubling"].windows == {"d1024": 1, "d1536": 2, "d2048": 2}
    assert result.mean.summary["terminal"].windows == {"d1024": 1, "d1536": 1}
    # Average forecast origins within each width first. Book and project slopes
    # contribute equally despite twice as many bytes in code.
    steps = (math.log2(254 / 128), math.log2(754 / 512))
    expected = (0.0004 * (1 + steps[0]) / 2 + 0.0006 * (2 + steps[1]) / 3 + 0.0008) / 3
    assert result.mean.summary["all"].methods["hold"]["full_mae"].value == pytest.approx(expected)
    stats = result.mean.summary["doubling"]
    assert stats.methods["hold"]["pass_rate"].value == pytest.approx(1 / 3)
    assert stats.methods["log"]["mean_worst"].high < 1e-13
    assert stats.methods["hold"]["g64_mae"].low < stats.methods["hold"]["g64_mae"].high
    # The document-specific term cancels on every paired draw.
    delta = result.mean_minus_raw["doubling"]["hold"]["g64_mae"]
    assert (delta.low, delta.high) == pytest.approx((-0.00012, -0.00012), abs=1e-14)
    assert result.mean_minus_raw["doubling"]["hold"]["pass_rate"].value == pytest.approx(1 / 3)
    existing = rolling_262.fit(tmp_path, panels, 1024)
    assert raw.windows == [w for w in existing.windows if w.prefix[-1] in mean_ladder.ORIGINS[w.recipient]]


def test_fresh_has_only_means_and_matches_individual_non_doubling_forecast(tmp_path):
    panels = _archive(tmp_path, "fresh", 1833)
    result = fit(tmp_path, panels, 1833)
    assert result.raw is None and not result.mean_minus_raw
    assert result.mean.summary["terminal"].windows == {"d1024": 1, "d1536": 1, "d2048": 1}
    last = result.mean.windows[-1]
    assert last.target == 1833 and last.prefix == (256, 512, 1024)
    reference = mean_ladder.fit(tmp_path, panels, "d2048", 1024, (1833,))
    for method, score in reference.verification["book_code"][1833].methods.items():
        assert last.error[method] == pytest.approx({k: x.value for k, x in score.error.items()}, abs=1e-14)


def test_exclusion_and_ceiling_apply_before_aggregation_to_both_runs(tmp_path):
    panels = _archive(tmp_path, "cross", 1833)
    skip = overlap_digest(panels["project262"].sha256, "b")
    for label in ("dir", "dirmean"):
        path = tmp_path / f"cg169-project262-d2048-262x16{label}-u1833-a.jsonl"
        path.write_text("hidden endpoint\n")
    result = fit(tmp_path, panels, 1024, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    assert result.raw is not None
    mean = 0.00004 * 4 * (2.5 + 3) / 2
    assert result.mean.windows[-1].error["hold"]["full"] == pytest.approx(mean)
    assert result.raw.windows[-1].error["hold"]["full"] == pytest.approx(mean + 0.00012)
    with pytest.raises(json.JSONDecodeError):
        fit(tmp_path, panels, 1833, exclude_overlap=skip)
