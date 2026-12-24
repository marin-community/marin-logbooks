# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from .chunk_boundary import CUT_PERIODIC_PILOTS, LONG_CUT_PILOTS
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .long_interleave import fit
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _archive(root, group, size, window):
    templates, panels = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        raw, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(s) for s in raw.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(label="longthree", steps=window, *, shock=0.0):
        endpoints = []
        for t in steps:
            pilot = {
                "dir": DIRECT_END if size == "d2048" and t > 128 else PILOTS[size],
                "cutperiod4": CUT_PERIODIC_PILOTS[size, 4],
                "longthree": LONG_CUT_PILOTS[size],
            }[label]
            path = _checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + t)
            endpoints.append(Endpoint(path, f"{pilot}-{t}", "master_params"))
        metadata = {"": {"checkpoint": endpoints[-1].path}}
        if len(steps) == 4:
            metadata["mean"] = TemporalMean(tuple(endpoints)).metadata()
        for suffix, identity in metadata.items():
            for tag, rows in templates.items():
                path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}-u{steps[-1]}-a.jsonl"
                with path.open("w") as stream:
                    for row in reversed(rows) if label == "longthree" else rows:
                        base = 0.8 - 0.001 * math.log2(steps[-1] / 64) - (0.002 if suffix else 0)
                        gap = (0.0006 if row["uid"] == "a" else 0.0002) * (2 if row["source"] == "code" else 1)
                        change = 0.0 if label == "dir" else gap * (1 if suffix else 0.5) + shock
                        loss = base + change if row["condition"] == "full" else 0.9
                        data = dict(
                            row,
                            size=size,
                            stage="ctx262k",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1,
                            bits=loss * row["n_bytes"],
                            **identity,
                        )
                        stream.write(json.dumps(data) + "\n")

    save("dir", (8, 16, 32, 64))
    save("cutperiod4", (8, 16, 32, 64))
    if window[-2] != 64:
        save("dir", (window[-2],))
    save("dir")
    return panels, save


@pytest.mark.parametrize(
    ("group", "size", "window", "full_batches"),
    [
        ("cross", "d768", (16, 32, 64, 95), 71),
        ("fresh", "d1024", (32, 64, 128, 254), 190),
        ("cross", "d1536", (128, 256, 512, 754), 565),
        ("cross", "d2048", (32, 64, 128, 256), 192),
    ],
)
def test_long_three_forecast_transfers_separate_64_gaps_and_raw_clock(tmp_path, group, size, window, full_batches):
    panels, save = _archive(tmp_path, group, size, window)
    frozen = fit(tmp_path, panels, size)
    assert frozen.full_batches == full_batches
    assert frozen.mean.actual is None and frozen.raw.actual is None
    save()
    result = fit(tmp_path, panels, size, verify=True)
    json.dumps(asdict(result), allow_nan=False)
    assert result.raw.forecast == frozen.raw.forecast
    assert result.mean.forecast == frozen.mean.forecast
    # The input pairs have byte ratio 1:3 in both sources. Code costs twice as much.
    for outcome, gap, gain in ((result.raw, 0.000225, 0), (result.mean, 0.00045, 0.002)):
        baseline = 0.8 - 0.001 * math.log2(window[-1] / 64) - gain
        for method, cost in (("zero", 0), ("primary", gap), ("half", gap / 2), ("local", -0.001 * math.log2(0.75))):
            prediction = outcome.forecast[method].levels["book_code"]
            assert prediction["full"].value == pytest.approx(baseline + cost)
            assert prediction["G64"].value == pytest.approx(0.9 - baseline - cost)
        # Per-document residuals cancel on every paired draw.
        assert outcome.errors["book_code"].max_absolute_error["primary"].high < 1e-14
        assert outcome.errors["book_code"].error["zero"]["full"].value == pytest.approx(-gap)
    assert result.mean.actual is not None and result.raw.actual is not None
    assert result.raw.actual.minus_full.noninferior["both_sources"].passed
    checks = result.mean.actual.minus_full.noninferior
    assert checks["book_code"].passed and not checks["both_sources"].passed
    # Need two copies of code b and fewer than two copies of book a.
    assert checks["both_sources"].pass_fraction == pytest.approx(0.25 * 0.75, abs=0.025)


def test_exclusion_applies_only_after_validation_and_no_long_prefix_is_needed(tmp_path):
    panels, save = _archive(tmp_path, "cross", "d768", (16, 32, 64, 95))
    skip = overlap_digest(panels["project262"].sha256, "a")
    save(shock=0.00003)
    result = fit(tmp_path, panels, "d768", verify=True, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    assert result.mean.actual is not None
    assert result.mean.actual.minus_full.noninferior["both_sources"].passed
    assert result.mean.errors["code"].error["primary"]["G64"].value == pytest.approx(0.00003)
    path = tmp_path / "cg169-project262-d768-262x16longthree-u95-a.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["prompt_hash"] = "mismatch"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        fit(tmp_path, panels, "d768", verify=True, exclude_overlap=skip)


def test_reject_wrong_branch_at_256_and_wrong_early_d2048_manifest(tmp_path):
    panels, save = _archive(tmp_path, "cross", "d2048", (32, 64, 128, 256))
    save()
    path = tmp_path / "cg169-crossbooks262-d2048-262x16longthreemean-u256-a.jsonl"
    control = tmp_path / "cg169-crossbooks262-d2048-262x16dirmean-u256-a.jsonl"
    path.write_bytes(control.read_bytes())
    frozen = fit(tmp_path, panels, "d2048")
    assert frozen.mean.forecast["primary"].minus_full.noninferior["book_code"].passed
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, "d2048", verify=True)
    control.write_text(control.read_text().replace(PILOTS["d2048"], DIRECT_END))
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, "d2048")
