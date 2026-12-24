# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial

import pytest

from .boundary_transfer import fit
from .chunk_boundary import CUT_PILOTS
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .repeat_262 import GROUPS, PANELS
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX


def _panel(root, group):
    panels, groups = {}, {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        directory = root / tag
        directory.mkdir()
        caps = {cap: [1] for cap in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
        path, corpus = ordinary_panel(directory, [(source, "a", "x", caps), (source, "b", "xé", caps)])
        groups[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels[tag] = Panel(corpus, groups[tag][0]["dataset_hash"])
    return panels, partial(_trial, root, groups)


def _trial(root, groups, size, target, effect, reset, *, observed=True, n_tokens=1):
    parent, start = DIRECT_65K[size]
    window = (8, 16, 32, 64) if target == 64 else (16, 32, 64, 128)

    def checkpoint(run, t):
        return f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + t}"

    def write(label, metadata, factor=0, *, full=False):
        for tag, rows in groups.items():
            source = PANELS[tag][0]
            # Each width has identical document noise, with opposite ranks by source.
            noise = {"a": 3, "b": -1} if source == "book" else {"a": -3, "b": 1}
            scale = 0.001 if source == "book" else 0.003
            with (root / f"cg169-{tag}-{size}-{label}-a.jsonl").open("w") as stream:
                for row in reversed(rows) if full else rows:
                    cap = row["condition"]
                    delta = {"4k": effect, "64k": -effect, "full": -3 * effect + noise[row["uid"]]}.get(cap, 0)
                    level = 0.7 + scale * factor * (reset + (delta if full else 0))
                    sample = dict(
                        row,
                        bits=level * row["n_bytes"],
                        n_tokens=n_tokens,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        **metadata,
                    )
                    del sample["token_bits"]
                    stream.write(json.dumps(sample) + "\n")

    write("65dir", {"checkpoint": checkpoint(parent, 0)})
    for arm, pilot in (("dir", PILOTS[size]), ("chunk", CUT_PILOTS[size])):
        if arm == "chunk" and not observed:
            continue
        run = f"grug/{pilot}"
        write(f"262x16{arm}-u{target}", {"checkpoint": checkpoint(run, target)}, 1, full=arm == "dir")
        endpoints = tuple(Endpoint(checkpoint(run, t), f"{arm}-{t}", "master_params") for t in window)
        write(f"262x16{arm}mean-u{target}", TemporalMean(endpoints).metadata(), 0.5, full=arm == "dir")


def test_cross_width_forecast_never_needs_recipient_cut_and_pairs_all_donor_errors(tmp_path):
    panels, trial = _panel(tmp_path, "cross")
    trial("d768", 64, 1, 2)
    trial("d1024", 64, 3, 4)
    trial("d1536", 64, 4, 9, observed=False)
    args = tmp_path, panels, "d1536", 64
    pending = fit(*args, mean=True)
    cold = pending.outcomes["book_code"]["mean"]
    assert cold.actual is None and not cold.error
    assert set(pending.checkpoints["d1536@64"]) == {"parent", "raw_full", "mean_full"}
    assert {k: v["4k"].value for k, v in cold.prediction.items()} == pytest.approx(
        {"primary": 0.002, "nearest": 0.003, "local": 0.013, "local_minus_donor_cut": 0.010, "zero": 0}
    )
    gain = cold.prediction["primary"]["G4"]
    # Extreme paired-source draws occur with probability 1/16 each. Weight by
    # bytes inside a source, draw sources independently, then give each half.
    assert (gain.low, gain.value, gain.high) == pytest.approx((0.0065, 0.008, 0.0105))
    trial("d1536", 64, 4, 9)
    checked = fit(*args, mean=True, verify=True)
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        for method, factor in (("raw", scale), ("mean", 0.5 * scale)):
            result = checked.outcomes[source][method]
            assert result.prediction == pending.outcomes[source][method].prediction
            assert result.actual["G64"].value == pytest.approx(0.008 * factor)
            assert result.error["primary"]["full"].value == pytest.approx(0.006 * factor)
            paired = result.max_absolute_error["primary"]
            assert (paired.low, paired.value, paired.high) == pytest.approx((0.008 * factor,) * 3)
            assert result.advantage_over_zero["primary"].value == pytest.approx(0.008 * factor)
            assert result.advantage_over_primary["nearest"].low == pytest.approx(0.004 * factor)


def test_registered_ladder_and_explicit_same_width_forecast_keep_update_windows_separate(tmp_path):
    panels, trial = _panel(tmp_path, "b262")
    trial("d768", 64, 1, 2)
    trial("d1024", 64, 3, 4)
    trial("d1536", 64, 8, 1)
    trial("d2048", 64, 6, 7)
    small = fit(tmp_path, panels, "d1024", 64, verify=True)
    assert small.outcomes["book"]["raw"].max_absolute_error["primary"].value == pytest.approx(0.008)
    top = fit(tmp_path, panels, "d2048", 64)
    assert top.outcomes["book"]["raw"].prediction["primary"]["full"].value == pytest.approx(-0.012)
    trial("d1536", 128, 4, 2)
    trial("d2048", 128, 5, 8, observed=False)
    cross = fit(tmp_path, panels, "d2048", 128, mean=True)
    prior = fit(tmp_path, panels, "d2048", 128, mean=True, from_64=True)
    assert cross.outcomes["book"]["mean"].prediction["primary"]["64k"].value == pytest.approx(-0.002)
    assert prior.outcomes["book"]["mean"].prediction["primary"]["64k"].value == pytest.approx(-0.003)
    assert prior.mean_windows == {"d2048@64": (8, 16, 32, 64), "d2048@128": (16, 32, 64, 128)}


def test_rejects_token_count_change_even_if_consistent_within_each_width(tmp_path):
    panels, trial = _panel(tmp_path, "fresh")
    trial("d768", 64, 1, 1)
    trial("d1024", 64, 2, 3, n_tokens=2)
    with pytest.raises(ValueError, match="Changed tokenization"):
        fit(tmp_path, panels, "d1024", 64)
