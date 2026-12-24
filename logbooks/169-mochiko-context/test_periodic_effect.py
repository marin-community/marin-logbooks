# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from .chunk_boundary import CUT_PERIODIC_PILOTS, CUT_PILOTS, PERIODIC_PILOTS
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .periodic_effect import PeriodicBatch, compare
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel


def _panel(root, group):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {k: [1] for k in HISTORY_GRID}
        raw, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        templates[tag] = rows

    def save(size, scale=1.0, *, period=None, recovery=0.5, tokens=1, batch=PeriodicBatch.FULL):
        start = DIRECT_65K[size][1]
        if period is None:
            runs = [("262x16dir", PILOTS[size], 1), ("262x16chunk", CUT_PILOTS[size], 0)]
            runs.append(("65matched", MATCHED_PILOTS[size], 0))
        elif batch == PeriodicBatch.CUT:
            runs = [(f"262x16cutperiod{period}", CUT_PERIODIC_PILOTS[size, period], recovery)]
        else:
            runs = [(f"262x16period{period}", PERIODIC_PILOTS[size, period], recovery)]
        for stem, pilot, retained in runs:
            window = offsets(size)[:4] if stem == "65matched" else (8, 16, 32, 64)
            sources = tuple(Endpoint(_checkpoint(f"grug/{pilot}", start + u), pilot, "master_params") for u in window)
            files = {"": {"checkpoint": sources[-1].path}, "mean": TemporalMean(sources).metadata()}
            for suffix, identity in files.items():
                for tag, examples in templates.items():
                    path = root / f"cg169-{tag}-{size}-{stem}{suffix}-u64-a.jsonl"
                    with path.open("w") as stream:
                        for row in reversed(examples) if period else examples:
                            first = row["uid"] == "a"
                            base = (0.9 if first else 0.5) + (0.0003 if stem == "65matched" else 0)
                            gap = (0.0012 if first else 0.0004) * (1 if row["source"] == "book" else 2)
                            delta = {"4k": 0.0001, "16k": -0.0002, "64k": 0, "full": -gap}.get(row["condition"], 0.02)
                            bpb = base + scale * retained * delta * (1 if suffix else 0.5)
                            record = dict(
                                row,
                                size=size,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                bits=row["n_bytes"] * bpb,
                                n_tokens=tokens,
                                **identity,
                            )
                            stream.write(json.dumps(record) + "\n")

    return panels, save


@pytest.mark.parametrize("group", ["cross", "fresh"])
def test_first_forecast_uses_only_controls_and_joint_pass_needs_both_domains(tmp_path, group):
    panels, save = _panel(tmp_path, group)
    save("d768")
    frozen = compare(tmp_path, panels, "d768", 2)
    assert frozen.transfer_status == "no smaller width"
    pooled = frozen.outcomes["book_code"]["mean"]
    assert pooled.actual is None and not pooled.error
    # Within-source weights are 1:3. Code has twice as many bytes and twice the effect.
    assert pooled.prediction["primary"]["full"].value == pytest.approx(0.00045)
    assert pooled.prediction["primary"]["G64"].value == pytest.approx(-0.00045)
    assert pooled.prediction["sqrt"]["full"].value == pytest.approx(0.0009 * (1 - 0.5**0.5))
    assert pooled.prediction["full"]["full"].value == 0
    assert pooled.prediction["cut"]["full"].value == pytest.approx(0.0009)
    save("d768", period=2)
    checked = compare(tmp_path, panels, "d768", 2, verify=True)
    verified = checked.outcomes["book_code"]["mean"]
    assert verified.prediction == pooled.prediction
    assert verified.max_absolute_error["primary"].high < 1e-14
    assert verified.periodic_minus_cut["actual"]["G64"].value == pytest.approx(0.00045)
    assert verified.periodic_minus_matched["actual"]["full"].value == pytest.approx(-0.00075)
    assert verified.joint["actual"]["full"].passed
    joint = checked.both_sources["mean"]["actual"]
    assert not joint["full"].passed and joint["matched"].passed and joint["cut"].passed
    # Only two copies of code b and fewer than two copies of book a pass together.
    assert joint["all"].pass_fraction == pytest.approx(0.25 * 0.75, abs=0.025)
    assert checked.both_sources["raw"]["actual"]["all"].passed
    json.dumps(asdict(checked), allow_nan=False)


def test_period_specific_transfer_refits_paired_g64_slope_on_each_draw(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d2048")
    fixed = compare(tmp_path, panels, "d2048", 4, transfer=False)
    for size, scale, retained in (("d768", 0, 0.1), ("d1024", 1, 0.8), ("d1536", 2, 0.6)):
        save(size, scale)
        save(size, scale, period=4, recovery=retained)
    frozen = compare(tmp_path, panels, "d2048", 4)

    # Use thousandths of a bit per byte. The zero-effect donor supplies no information.
    def slope(g):
        return (g**2 * 0.8 + (2 * g) ** 2 * 0.6 + 0.5**2 / 4) / (g**2 + (2 * g) ** 2 + 0.5**2)

    rate = frozen.recovery["mean"]["transfer"]
    # With two documents per source, both extreme joint resamples occur >2.5% of the time.
    assert (rate.low, rate.value, rate.high) == pytest.approx((slope(0.6), slope(0.9), slope(1.8)))
    assert frozen.recovery["raw"]["transfer"].value == pytest.approx(slope(0.45))
    for source in ("book", "code", "book_code"):
        forecast = frozen.outcomes[source]["mean"]
        assert forecast.prediction["transfer"]["16k"].value == pytest.approx(0.0002 * (1 - slope(0.9)))
        assert forecast.prediction["primary"] == fixed.outcomes[source]["mean"].prediction["primary"]
    save("d2048", period=4, recovery=0.25)
    checked = compare(tmp_path, panels, "d2048", 4, verify=True)
    assert checked.recovery == frozen.recovery
    result = checked.outcomes["book_code"]["mean"]
    assert result.prediction == frozen.outcomes["book_code"]["mean"].prediction
    assert result.max_absolute_error["primary"].high < 1e-14
    assert result.max_absolute_error["full"].value == pytest.approx(0.000675)
    assert result.advantage_over_primary["transfer"].high < 0


def test_three_quarters_interpolates_from_same_width_half_without_seeing_recipient(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    for size in ("d768", "d1024"):
        save(size)
    save("d768", period=4, batch=PeriodicBatch.CUT, recovery=0.8)
    save("d1024", period=2, recovery=0.6)
    forecast = compare(tmp_path, panels, "d1024", 4, periodic_batch=PeriodicBatch.CUT)
    pooled = forecast.outcomes["book_code"]["mean"]
    assert pooled.prediction["primary"]["full"].value == pytest.approx(0.000225)
    assert pooled.prediction["midpoint"]["G64"].value == pytest.approx(-0.00018)
    assert pooled.prediction["midpoint"]["16k"].value == pytest.approx(0.00004)
    assert 0.75 < forecast.recovery["mean"]["transfer"].value < 0.8
    save("d1024", period=4, batch=PeriodicBatch.CUT, recovery=0.8)
    checked = compare(tmp_path, panels, "d1024", 4, periodic_batch=PeriodicBatch.CUT, verify=True, gpu_hours=(8, 7))
    result = checked.outcomes["book_code"]["mean"]
    assert result.prediction == pooled.prediction
    assert result.max_absolute_error["midpoint"].high < 1e-14
    assert result.max_absolute_error["primary"].value == pytest.approx(0.000045)
    assert checked.timing is not None
    assert checked.timing.qualified_speedup["mean"] == pytest.approx(8 / 7)


def test_overlap_removal_follows_validation_and_keeps_source_weights(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d768")
    save("d768", period=2)
    skip = overlap_digest(panels["project262"].sha256, "a")
    result = compare(tmp_path, panels, "d768", 2, verify=True, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    actual = result.outcomes["book_code"]["mean"].actual
    assert actual is not None and actual["full"].value == pytest.approx(0.00035)
    path = tmp_path / "cg169-project262-d768-262x16period2mean-u64-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(r for r in rows if r["uid"] == "a" and r["condition"] == "128k")["prompt_hash"] = "changed"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    compare(tmp_path, panels, "d768", 2, exclude_overlap=skip)
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, "d768", 2, verify=True, exclude_overlap=skip)


def test_spliced_period_and_tokenization_fail_before_contrasts(tmp_path):
    panels, save = _panel(tmp_path, "fresh")
    save("d768")
    save("d768", period=4)
    save("d1024", tokens=2)
    with pytest.raises(ValueError, match="token counts"):
        compare(tmp_path, panels, "d1024", 4)
    save("d1024")
    save("d1024", period=4)
    path = tmp_path / "cg169-fresh262-d1024-262x16period4mean-u64-a.jsonl"
    path.write_text(path.read_text().replace(PERIODIC_PILOTS["d1024", 4], PERIODIC_PILOTS["d1024", 2]))
    compare(tmp_path, panels, "d1024", 4)
    with pytest.raises(ValueError, match="four-save window"):
        compare(tmp_path, panels, "d1024", 4, verify=True)
    with pytest.raises(ValueError, match="project262"):
        compare(tmp_path, panels, "d1024", 4, exclude_overlap="0" * 64)


def test_timing_requires_measured_quality_and_guards_short_loss_and_gain_separately(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d768")
    save("d768", period=2, recovery=0.9)
    with pytest.raises(ValueError, match="--verify"):
        compare(tmp_path, panels, "d768", 2, gpu_hours=(8, 5))

    def measured():
        return compare(tmp_path, panels, "d768", 2, verify=True, gpu_hours=(8, 5))

    clean = measured()
    assert clean.timing is not None and clean.timing.qualified_speedup["mean"] == 1.6
    path = tmp_path / "cg169-crossbooks262-d768-262x16period2mean-u64-a.jsonl"
    original = path.read_text()
    # A lower 64K loss can erase G64 even when the full BPB penalty remains small.
    for cap, penalty in (("16k", 0.0006), ("64k", -0.0006)):
        rows = [json.loads(line) for line in original.splitlines()]
        for row in rows:
            if row["condition"] == cap:
                row["bits"] += penalty * row["n_bytes"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        checked = measured()
        assert checked.outcomes["book_code"]["mean"].joint["actual"]["full"].passed
        assert checked.timing is not None and checked.timing.qualified_speedup == {"mean": None, "raw": 1.6}


def test_no_donor_signal_returns_the_linear_prior(tmp_path):
    panels, save = _panel(tmp_path, "fresh")
    save("d768", scale=0)
    save("d768", period=2)
    save("d1024")
    result = compare(tmp_path, panels, "d1024", 2)
    assert result.recovery["mean"]["transfer"] == result.recovery["mean"]["primary"]
    assert result.recovery["raw"]["transfer"] == result.recovery["raw"]["primary"]
