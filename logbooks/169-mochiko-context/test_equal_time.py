# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .chunk_boundary import ADAPTIVE_PILOTS, HALF_CUT_PILOTS, LONG_CUT_PILOTS, TERMINAL_CUT_PILOTS
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .equal_time import Costs, _compare, _match, fit
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

COSTS = Costs(100, 220, 160)
SLOPE = 1 / 256


def _archive(root, size, saves, label, run, group="cross", *, changed=False):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        folder = root / tag
        folder.mkdir()
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "x"
        caps = {c: [1] for c in HISTORY_GRID}
        raw, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        templates[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(window, treatment=False):
        endpoints = []
        for t in window:
            owner = DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]
            path = _checkpoint("grug/" + (run if treatment else owner), DIRECT_65K[size][1] + t)
            altered = changed and window == saves[1:] and not treatment and t == saves[-2]
            endpoints.append(Endpoint(path, "changed" if altered else str(t), "master_params"))
        metadata = TemporalMean(tuple(endpoints)).metadata()
        arm = label if treatment else "dir"
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-{size}-262x16{arm}mean-u{window[-1]}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if treatment else rows:
                    first = row["uid"] == "a"
                    progress = float(window == saves[1:])
                    if treatment:
                        progress = 0.25 if first else 0.75 if row["source"] == "code" else 0.5
                    loss = 0.875 if first else 0.625
                    if row["condition"] == "full":
                        loss -= 1 / 64 + SLOPE * progress
                    record = dict(
                        row,
                        **metadata,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * row["n_bytes"],
                    )
                    del record["token_bits"]
                    stream.write(json.dumps(record) + "\n")

    save(saves[:-1])
    save(saves[1:])
    save(saves[1:], True)
    return panels


def test_matched_time_and_inverse_use_paired_both_source_stops(tmp_path):
    panels = _archive(tmp_path, "d1024", (16, 32, 64, 128, 254), "longcut7", ADAPTIVE_PILOTS["d1024", 7])
    result = fit(tmp_path, panels, "d1024", "cut7", COSTS)
    json.dumps(asdict(result), allow_nan=False)
    assert result.equivalent_ordinary_update == 191
    weight = math.log(191 / 128) / math.log(254 / 128)
    # Original targets have byte weights 1:3 within each domain. Code has twice as many bytes.
    for source, strength in (("book", 0.4375), ("code", 0.625), ("book_code", 0.53125)):
        delta = result.log.cut_minus_ordinary[source]
        assert delta["G64"].value == pytest.approx((strength - weight) * SLOPE)
        assert delta["full"].value == pytest.approx((weight - strength) * SLOPE)
        assert result.log.ordinary[source]["G64"].value == pytest.approx(1 / 64 + weight * SLOPE)
        assert result.log.earliest[source].updates_in_bracket == pytest.approx((128 * (254 / 128) ** strength, 254))
    both = result.log.earliest["both_sources"]
    assert both.status == "crossing"
    ratio = (100 + 120 * (128 * (254 / 128) ** 0.625 - 128) / 126) / 160
    assert both.ratio_bounds == pytest.approx((ratio, ratio))
    assert both.counts["crossing"] == 4000
    assert result.linear.earliest["both_sources"].ratio_bounds == pytest.approx((175 / 160,) * 2)
    assert result.linear.strict["book_code"].passed
    assert not result.linear.strict["both_sources"].passed
    assert result.linear.noninferior["both_sources"].passed
    assert not result.log.noninferior["both_sources"].passed
    assert result.log.strict["code"].passed
    assert result.log.cut_minus_ordinary["code"]["full"].low == pytest.approx((weight - 0.75) * SLOPE)
    skip = overlap_digest(panels["project262"].sha256, "a")
    kept = fit(tmp_path, panels, "d1024", "cut7", COSTS, exclude_overlap=skip)
    assert kept.documents["code"] == 1
    assert kept.linear.earliest["both_sources"].crossing_ratio_95 == pytest.approx((190 / 160,) * 2)


@pytest.mark.parametrize(
    "size,saves,arm,label,run,pilot",
    [
        ("d768", (8, 16, 32, 64, 95), "cut4", "longthree", LONG_CUT_PILOTS["d768"], False),
        ("d1536", (64, 128, 256, 512, 754), "cut9", "longcut9", ADAPTIVE_PILOTS["d1536", 9], False),
        ("d2048", (16, 32, 64, 128, 256), "half4", "halfcut4", HALF_CUT_PILOTS["d2048"], True),
        ("d2048", (16, 32, 64, 128, 256), "cut7", "longcut7", ADAPTIVE_PILOTS["d2048", 7], True),
        ("d2048", (128, 256, 512, 1024, 1833), "cut7", "terminalcut7", TERMINAL_CUT_PILOTS[7], False),
        ("d2048", (128, 256, 512, 1024, 1833), "half4", "terminalcut4", TERMINAL_CUT_PILOTS[4], False),
    ],
)
def test_standalone_cut_paths_and_restart_aware_ordinary_windows(tmp_path, size, saves, arm, label, run, pilot):
    panels = _archive(tmp_path, size, saves, label, run, "fresh")
    result = fit(tmp_path, panels, size, arm, Costs(1, 2, 2), pilot=pilot)
    assert result.log.ordinary == result.ordinary
    assert result.log.earliest["book_code"].updates_in_bracket[0] == pytest.approx(
        saves[-2] * (saves[-1] / saves[-2]) ** 0.53125
    )
    with pytest.raises(ValueError, match="bracket"):
        fit(tmp_path, panels, size, arm, Costs(1, 2, 0.99), pilot=pilot)


def test_crossing_requires_one_stop_even_when_both_domains_are_individually_feasible():
    previous = np.zeros((2, 101, 5))
    ordinary = np.zeros_like(previous)
    # Books require z >= .75 on full and gain. Code incurs a short penalty above z = .25.
    previous[0, :, 3:] = (0.003, -0.003)
    ordinary[0, :, 3:] = (-0.001, 0.001)
    ordinary[1, :, 0] = 0.002
    result = _compare(previous, ordinary, np.zeros_like(previous), (100, 200), COSTS, log=False)
    assert result.earliest["book"].updates_in_bracket == pytest.approx((175, 200))
    assert result.earliest["code"].updates_in_bracket == pytest.approx((100, 125))
    assert result.earliest["code"].ratio_bounds == (None, 100 / 160)
    joint = result.earliest["both_sources"]
    assert joint.status == "unresolved"
    assert joint.counts["unresolved"] == 100
    assert joint.ratio_bounds == joint.ratio_95_bounds == (None, None)


def test_censoring_does_not_turn_unknown_tails_into_observed_ratios():
    # Crossing, already passing, still approaching, incompatible and flat draws.
    a = np.array([[1, -1], [-1, 0], [2, -1], [3, -1], [1, -1]], dtype=float)
    b = np.array([[-1, 1], [-1, -1], [1, -1], [-1, 3], [1, -1]], dtype=float)
    sample = [2, *list(range(5)) * 100]
    result = _match(a[sample], b[sample], (100, 200), COSTS, log=False)
    assert result.status == "right"
    assert result.ratio_bounds == (220 / 160, None)
    assert result.counts == {"crossing": 100, "left": 100, "right": 100, "unresolved": 200}
    assert result.ratio_95_bounds == (None, None)
    assert result.crossing_ratio_95 == pytest.approx((1, 1))
    # A single censored draw at each end leaves both 95% bounds identifiable.
    sample = [0] * 999 + [1, 2]
    exact = _match(a[sample], b[sample], (100, 200), COSTS, log=False)
    assert exact.updates_in_bracket == (150, 150)
    assert exact.ratio_95_bounds == (1, 1)


def test_ordinary_saves_must_have_identical_manifests_across_the_two_means(tmp_path):
    panels = _archive(tmp_path, "d1024", (16, 32, 64, 128, 254), "longcut7", ADAPTIVE_PILOTS["d1024", 7], changed=True)
    with pytest.raises(ValueError, match="Changed checkpoint across overlapping means"):
        fit(tmp_path, panels, "d1024", "cut7", COSTS)


@pytest.mark.parametrize(
    "size,arm,saves,label,cut_run,run,window,costs,group",
    [
        (
            "d768",
            "half4",
            (8, 16, 32, 64, 95),
            "halfcut4",
            HALF_CUT_PILOTS["d768"],
            "cg169-d768-262k-x16-85-direct65-inherit-b080e933",
            (13, 26, 53, 85),
            Costs(554.788, 710.788, 662.236),
            "cross",
        ),
        (
            "d1024",
            "cut7",
            (16, 32, 64, 128, 254),
            "longcut7",
            ADAPTIVE_PILOTS["d1024", 7],
            "cg169-d1024-262k-x16-230-direct65-inherit-606eb949",
            (29, 58, 116, 230),
            Costs(1522.512, 2723.512, 2496.533),
            "fresh",
        ),
    ],
)
def test_verify_fresh_control_at_integer_stop_keeps_the_fractional_projection(
    tmp_path, size, arm, saves, label, cut_run, run, window, costs, group
):
    panels = _archive(tmp_path, size, saves, label, cut_run, group)
    args = tmp_path, panels, size, arm, costs
    frozen = fit(*args)
    assert frozen.verification is None
    first, last = saves[-2:]
    rounded = math.log(window[-1] / first) / math.log(last / first)
    endpoints = tuple(
        Endpoint(_checkpoint("grug/" + run, DIRECT_65K[size][1] + t), f"new-{t}", "master_params") for t in window
    )
    metadata = TemporalMean(endpoints).metadata()
    # The synthetic control follows log updates, plus a full-loss shock and a code-only short improvement.
    for tag in panels:
        prefix = f"cg169-{tag}-{size}-262x16"
        previous = tmp_path / f"{prefix}dirmean-u{first}-a.jsonl"
        target = tmp_path / f"{prefix}shortermean-u{window[-1]}-a.jsonl"
        with target.open("w") as stream:
            for row in map(json.loads, reversed(previous.read_text().splitlines())):
                row.update(metadata)
                if row["condition"] == "full":
                    row["bits"] += (0.00013 - SLOPE * rounded) * row["n_bytes"]
                if row["condition"] == "16k" and row["source"] == "code":
                    row["bits"] -= 0.00065 * row["n_bytes"]
                stream.write(json.dumps(row) + "\n")
    verified = fit(*args, verify_shorter=True)
    assert verified.log == frozen.log
    assert verified.linear == frozen.linear
    check = verified.verification
    assert check is not None
    assert check.sources == endpoints
    assert check.short_guard["book_code"].passed
    assert not check.short_guard["both_sources"].passed
    assert check.cut_minus_shorter["code"]["full"].value == pytest.approx((rounded - 0.625) * SLOPE - 0.00013)
    assert check.log.rounded_ordinary["book"]["full"].value == pytest.approx(0.6875 - 1 / 64 - SLOPE * rounded)
    assert check.log.error["book"]["full"].value == pytest.approx((rounded - frozen.log.weight) * SLOPE - 0.00013)
    error = check.log.rounded_error["book_code"]["full"]
    assert (error.low, error.value, error.high) == pytest.approx((-0.00013,) * 3)
    assert check.linear.rounded_weight == pytest.approx((window[-1] - first) / (last - first))
    assert check.log.rounded_max_error["code"].low == pytest.approx(0.00065)
    json.dumps(asdict(verified), allow_nan=False)


def test_shorter_requires_the_registered_clock_and_trajectory(tmp_path):
    panels = _archive(tmp_path, "d1024", (16, 32, 64, 128, 254), "longcut7", ADAPTIVE_PILOTS["d1024", 7])
    args = tmp_path, panels, "d1024", "cut7"
    with pytest.raises(ValueError, match="rounding to the registered 230"):
        fit(*args, COSTS, verify_shorter=True)
    for tag in panels:
        prefix = f"cg169-{tag}-d1024-262x16"
        target = tmp_path / f"{prefix}shortermean-u230-a.jsonl"
        target.write_bytes((tmp_path / f"{prefix}dirmean-u254-a.jsonl").read_bytes())
    with pytest.raises(ValueError, match="four-save window"):
        fit(*args, Costs(1522.512, 2723.512, 2496.533), verify_shorter=True)
