# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from .chunk_boundary import ADAPTIVE_PILOTS, LONG_CUT_PILOTS
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .repeat_interleave import fit as replicate
from .repeat_pilots import interleave_pilot
from .risk_interleave import fit, timing
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _archive(root, size, window, *, project=True, fresh_short=0.0):
    panels, templates = {}, {}
    for tag in (*GROUPS["cross"], *GROUPS["fresh"]):
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "q"
        folder = root / tag
        folder.mkdir()
        caps = {cap: [1] for cap in HISTORY_GRID}
        raw, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        templates[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(period, ratio, *, seed=None):
        label = {0: "dir", 4: "longthree"}.get(period, f"longcut{period}")
        if seed is not None:
            label += f"s{seed}"
        endpoints = []
        for t in window:
            if seed is not None:
                pilot = interleave_pilot(seed, "cut7" if period else "full")
            elif period == 0:
                pilot = DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]
            elif period == 4:
                pilot = LONG_CUT_PILOTS[size]
            else:
                pilot = ADAPTIVE_PILOTS[size, period]
            path = _checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + t)
            endpoints.append(Endpoint(path, f"hash-{t}", "master_params"))
        identity = TemporalMean(tuple(endpoints)).metadata()
        for tag, rows in templates.items():
            out = root / f"cg169-{tag}-{size}-262x16{label}mean-u{window[-1]}-a.jsonl"
            with out.open("w") as stream:
                for item in reversed(rows) if period == 4 else rows:
                    # Project loses .0006 G64, despite costing only .0003 on full BPB.
                    gap = 0.0
                    if project and tag == "project262":
                        gap = 0.0018 if item["uid"] == "a" else 0.0002
                    delta = {
                        "4k": -0.002,
                        "16k": fresh_short if tag == "newbooks262" else 0.0,
                        "64k": -gap / 2,
                        "full": gap / 2,
                    }
                    loss = 0.8 + ratio * delta.get(item["condition"], 0.0)
                    row = dict(
                        item,
                        **identity,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * item["n_bytes"],
                    )
                    del row["token_bits"]
                    stream.write(json.dumps(row) + "\n")

    save(0, 0.0)
    save(4, 1.0)
    return panels, save


@pytest.mark.parametrize(
    "size,window,cuts,reference", [("d768", (16, 32, 64, 95), 14, 24), ("d2048", (32, 64, 128, 256), 37, 64)]
)
def test_one_period_locks_to_lost_gain_and_tracks_paired_documents_after_exclusion(
    tmp_path, size, window, cuts, reference
):
    panels, save = _archive(tmp_path, size, window)
    skip = overlap_digest(panels["project262"].sha256, "a")
    frozen = fit(tmp_path, panels, size)
    assert frozen.period == 7 and frozen.max_guard_cost == pytest.approx(0.0006)
    assert (frozen.cuts, frozen.three_cuts, frozen.cuts_in_mean) == (cuts, reference, (64,))
    assert frozen.outcomes["cross"].actual is None
    ratio = cuts / reference
    save(7, ratio)
    checked = fit(tmp_path, panels, size, verify=True, exclude_overlap=skip)
    json.dumps(asdict(checked), allow_nan=False)
    assert checked.period == 7 and checked.documents["excluded_project262"] == 1
    for group in ("cross", "fresh"):
        outcome = checked.outcomes[group]
        assert frozen.outcomes[group].forecast == outcome.forecast
        assert outcome.errors["book_code"]["primary"].max_error.high < 1e-14
        assert outcome.actual is not None and outcome.actual.minus_full.noninferior["both_sources"].passed
    cross = checked.outcomes["cross"]
    for method, coeff in (("primary", ratio), ("sqrt", math.sqrt(ratio)), ("zero", 0)):
        pred = cross.forecast[method]
        assert pred.levels["code"]["full"].value == pytest.approx(0.8 + coeff * 0.0003)
        assert pred.minus_full.delta["book_code"]["G64"].value == pytest.approx(-coeff * 0.0003)
    assert cross.actual is not None
    # A repeated project a is the only failing paired resample.
    assert cross.actual.minus_full.noninferior["both_sources"].pass_fraction == pytest.approx(0.75, abs=0.025)
    absent = checked.outcomes["cross_excluded"]
    assert absent.actual is not None and absent.actual.minus_full.noninferior["both_sources"].pass_fraction == 1
    assert absent.forecast["primary"].minus_full.delta["code"]["G64"].value == pytest.approx(-ratio * 0.0002)


def test_fresh_loss_can_force_cap_without_guaranteeing_noninferiority(tmp_path):
    panels, save = _archive(tmp_path, "d1024", (32, 64, 128, 254), fresh_short=0.0014)
    save(10, 26 / 64)
    result = fit(tmp_path, panels, "d1024", verify=True, wall=(128, 64), gpu_hours=(32, 40))
    assert result.period == 10 and result.max_guard_cost == pytest.approx(0.0014)
    assert not result.outcomes["fresh"].forecast["primary"].minus_full.noninferior["both_sources"].passed
    assert result.timings["wall"].predicted == 102
    assert result.timings["gpu_hours"].saved == -3.25
    with pytest.raises(ValueError, match="both complete"):
        fit(tmp_path, {k: panels[k] for k in GROUPS["cross"]}, "d1024")


def test_improved_short_losses_do_not_increase_period_and_wrong_candidate_is_sealed(tmp_path):
    panels, save = _archive(tmp_path, "d1536", (128, 256, 512, 754), project=False)
    save(5, 151 / 189)
    path = tmp_path / "cg169-fresh262-d1536-262x16longcut5mean-u754-a.jsonl"
    path.write_bytes((tmp_path / "cg169-fresh262-d1536-262x16longthreemean-u754-a.jsonl").read_bytes())
    result = fit(tmp_path, panels, "d1536")
    assert result.period == 5 and result.max_guard_cost == 0
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, "d1536", verify=True)


def test_linear_timing_uses_integer_cuts_and_keeps_negative_savings():
    estimate = timing(95, 7, full=100, three=76)
    assert estimate.saved == 14
    assert estimate.fraction_saved == pytest.approx(0.14)
    assert estimate.speedup == pytest.approx(100 / 86)
    assert timing(95, 7, full=100, three=124).predicted == 114


def test_repeat_pass_requires_each_shuffle_even_when_average_qualifies(tmp_path):
    panels, save = _archive(tmp_path, "d1024", (32, 64, 128, 254))
    save(7, 0.5)
    prior = replicate(tmp_path, panels)
    assert not prior.verified and prior.both_repeats_pass is None
    save(0, 0.0, seed=262145)
    save(7, 0.5, seed=262145)
    early = replicate(tmp_path, panels, (262145,))
    assert early.forecast == prior.forecast
    assert early.verified[262145].errors["cross"]["code"]["original"].max_error.value == pytest.approx(0)
    assert early.verified[262145].passed and early.repeat_mean is None
    save(0, 0.25, seed=262146)
    save(7, 1.25, seed=262146)
    result = replicate(tmp_path, panels, (262145, 262146))
    assert result.forecast == prior.forecast
    assert result.both_repeats_pass is False
    assert result.repeat_mean is not None and result.repeat_mean.passed
    assert result.repeat_mean.panels["cross"].delta["code"]["G64"].value == pytest.approx(-0.00045)
    assert result.verified[262146].panels["fresh"].noninferior["both_sources"].passed
    assert result.verified[262146].panels["cross"].delta["code"]["G64"].value == pytest.approx(-0.0006)
    json.dumps(asdict(result), allow_nan=False)


def test_repeat_rejects_using_original_seed_as_a_new_shuffle(tmp_path):
    panels, save = _archive(tmp_path, "d1024", (32, 64, 128, 254))
    save(7, 0.5)
    save(0, 0.0, seed=262145)
    save(7, 0.5, seed=262145)
    stem = "cg169-project262-d1024-262x16longcut7"
    original = tmp_path / f"{stem}mean-u254-a.jsonl"
    repeat = tmp_path / f"{stem}s262145mean-u254-a.jsonl"
    repeat.write_bytes(original.read_bytes())
    with pytest.raises(ValueError, match="four-save window"):
        replicate(tmp_path, panels, (262145,))
