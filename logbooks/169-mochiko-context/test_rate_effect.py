# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from . import train
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .pool_effect import Forecast
from .rate_effect import compare
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import RATE_PILOTS, TemporalMean
from .testing_policy import ordinary_panel


@pytest.mark.parametrize(("size", "arm"), RATE_PILOTS)
def test_score_registry_selects_exact_training_rate_and_trajectory(size, arm):
    step = train.pilot(
        size,
        phase="262k",
        mix=train.LongMix(16.0),
        from_direct_65k=True,
        attention=train.Attention.INHERIT,
        lr_multiplier=0.5,
        global_attention_lr_multiplier=2.0 if arm == "focus" else 1.0,
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
        version="2026.12.23",
        wandb_mode="offline",
        updates=64,
        at_update=(8, 16, 32),
    )
    assert step.name == f"grug/{RATE_PILOTS[size, arm]}"


def _loss(row, size, name):
    book, first = row["source"] == "book", row["uid"] == "a"
    cap = row["condition"]
    # Treatment effects scale with each document's absolute raw-mean gap.
    gaps = {"d1024": 0.001 if book == first else 0.003, "d1536": 0.004 if book else 0.0005, "d2048": 0.001}
    gap = gaps[size]
    bpb = 0.91 if first else 0.53
    if name == "65dir":
        return bpb + 0.0003
    if "mean" in name:
        bpb -= gap * {"4k": 1, "16k": -3, "64k": 2}.get(cap, 10)
        gap /= 2
    if "matched" in name:
        return bpb + 0.0002
    if "dir" in name:
        return bpb
    focus = "focus" in name
    change = {
        "4k": 0.05,
        "16k": 0.30 if focus else 0.15,
        "32k": 0.80,
        "64k": -0.12 if focus else -0.15,
        "full": (-1.1 if focus else -0.8) * (1 if book else 3),
    }
    return bpb + gap * change.get(cap, 0)


def _panel(root, group):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {cap: [1] for cap in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
        path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        templates[tag] = rows

    def save(size, *, treatments=True):
        parent, start = DIRECT_65K[size]
        steps = (8, 16, 32, 64)
        runs = [("262x16dir", PILOTS[size], steps), ("65matched", MATCHED_PILOTS[size], offsets(size)[:4])]
        if treatments:
            runs.extend((f"262x16{arm}", RATE_PILOTS[size, arm], steps) for arm in ("half", "focus"))
        files = {"65dir": {"checkpoint": _checkpoint(parent, start)}}
        for name, pilot, window in runs:
            sources = tuple(Endpoint(_checkpoint(f"grug/{pilot}", start + t), pilot, "master_params") for t in window)
            files[f"{name}-u64"] = {"checkpoint": sources[-1].path}
            files[f"{name}mean-u64"] = TemporalMean(sources).metadata()
        for name, identity in files.items():
            for tag, rows in templates.items():
                with (root / f"cg169-{tag}-{size}-{name}-a.jsonl").open("w") as output:
                    for row in reversed(rows) if "half" in name else rows:
                        record = dict(
                            row,
                            bits=row["n_bytes"] * _loss(row, size, name),
                            stage="ctx262k",
                            size=size,
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                            **identity,
                        )
                        output.write(json.dumps(record) + "\n")

    return panels, save


def _observed(comparison: Forecast, metric: str) -> float:
    assert comparison.actual is not None
    return comparison.actual[metric].value


def test_measurement_pools_bytes_before_domains_and_checks_each_short_cap(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d1024")
    result = compare(tmp_path, panels, "d1024", verify=True)
    raw, mean = (result.outcomes["book_code"][k] for k in ("raw", "mean"))
    # Document weights are 1:3 within each domain, then 1:1 across domains.
    half = raw["half_minus_regular"]
    assert _observed(half, "full") == pytest.approx(-0.0028)
    assert _observed(half, "G64") == pytest.approx(0.0025)
    assert half.joint["actual"].passed
    assert _observed(raw["focus_minus_regular"], "16k") == pytest.approx(0.0006)
    assert not raw["focus_minus_regular"].joint["actual"].passed
    assert mean["focus_minus_regular"].joint["actual"].passed
    assert _observed(raw["focus_minus_half"], "full") == pytest.approx(-0.00105)
    assert _observed(raw["half_minus_matched"], "full") == pytest.approx(-0.003)
    assert _observed(mean["half_minus_matched"], "full") == pytest.approx(-0.0016)
    assert _observed(mean["half_minus_parent"], "full") == pytest.approx(-0.0217)
    assert result.matched_over_full_flops == pytest.approx(170 / 169.722209228507)


@pytest.mark.parametrize("group", ["cross", "fresh"])
def test_blind_forecast_rescales_within_source_and_document_draw(tmp_path, group):
    panels, save = _panel(tmp_path, group)
    save("d1024")
    save("d1536", treatments=False)
    frozen = compare(tmp_path, panels, "d1536")
    effect = frozen.outcomes["book_code"]["raw"]["half_minus_regular"]
    assert effect.actual is None
    assert effect.prediction["primary"]["full"].value == pytest.approx(-0.0022)
    assert effect.prediction["constant"]["full"].value == pytest.approx(-0.0028)
    ratio = frozen.scale["book"]["d1024"]
    assert (ratio.low, ratio.value, ratio.high) == pytest.approx((4 / 3, 1.6, 4))
    save("d1536")
    checked = compare(tmp_path, panels, "d1536", verify=True)
    json.dumps(asdict(checked), allow_nan=False)
    verified = checked.outcomes["book_code"]["raw"]["half_minus_regular"]
    assert verified.prediction == effect.prediction
    # The gap ratio cancels the donor's title variation only for correctly paired draws.
    assert verified.max_absolute_error["primary"].high < 1e-12
    assert verified.advantage_over_constant.value > 0


def test_two_donor_transfer_on_panel_without_16k(tmp_path):
    panels, save = _panel(tmp_path, "b262")
    for size in ("d1024", "d1536", "d2048"):
        save(size)
    checked = compare(tmp_path, panels, "d2048", verify=True)
    assert checked.short_gap["book"]["d1024"].value == pytest.approx(0.00375)
    effect = checked.outcomes["book"]["raw"]["half_minus_regular"]
    assert set(effect.actual) == {"4k", "64k", "full", "G4", "G64"}
    assert effect.prediction["constant"]["full"].value == pytest.approx(-0.8 * (0.0025 + 0.004) / 2)
    assert effect.max_absolute_error["primary"].high < 1e-12


def test_rejects_spliced_window_and_cross_width_token_change(tmp_path):
    panels, save = _panel(tmp_path, "b262")
    save("d1024")
    save("d1536")
    path = tmp_path / "cg169-b262-d1536-262x16halfmean-u64-a.jsonl"
    path.write_text(path.read_text().replace("step-92439", "step-92440"))
    compare(tmp_path, panels, "d1536")
    with pytest.raises(ValueError, match="four-save window"):
        compare(tmp_path, panels, "d1536", verify=True)
    for path in tmp_path.glob("cg169-b262-d1024-*.jsonl"):
        path.write_text(path.read_text().replace('"n_tokens": 1', '"n_tokens": 2'))
    with pytest.raises(ValueError, match="token counts across widths"):
        compare(tmp_path, panels, "d1536")
