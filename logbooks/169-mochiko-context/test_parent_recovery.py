# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial

import pytest

from .chunk_effect import paired_effects
from .direct_262 import METRICS, PILOTS, _summary
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .parent_recovery import fit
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


def _trial(root, groups, size, target, harm, *, post=True):
    parent, start = DIRECT_65K[size]
    pilot = f"grug/{PILOTS[size]}"

    def checkpoint(run, t):
        return f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + t}"

    def write(label, metadata, step):
        for tag, rows in groups.items():
            book = PANELS[tag][0] == "book"
            scale = 0.001 if book else 0.003
            with (root / f"cg169-{tag}-{size}-{label}-a.jsonl").open("w") as stream:
                for row in reversed(rows) if step else rows:
                    # One doc is harmed and the other helped. Their ranks reverse by source.
                    harmed = row["uid"] == ("a" if book else "b")
                    gain = -harm / (2 if step else 1) if harmed else 12 + 2 * step
                    shifts = {"4k": 0.5 * step, "64k": step, "full": step - gain}
                    level = 0.7 + scale * shifts.get(row["condition"], 0)
                    sample = dict(
                        row,
                        bits=level * row["n_bytes"],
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

    write("65dir", {"checkpoint": checkpoint(parent, 0)}, 0)
    if post:
        write(f"262x16dir-u{target}", {"checkpoint": checkpoint(pilot, target)}, 1)
        window = (8, 16, 32, 64) if target == 64 else (16, 32, 64, 128)
        sources = tuple(Endpoint(checkpoint(pilot, t), f"{size}-{t}", "master_params") for t in window)
        write(f"262x16dirmean-u{target}", TemporalMean(sources).metadata(), 2)


def test_held_out_recipient_does_not_need_any_post_training_file_and_recovers_half_the_signed_gap(tmp_path):
    panels, trial = _panel(tmp_path, "cross")
    trial("d768", 64, 4)
    trial("d1024", 64, 8)
    trial("d1536", 64, 14, post=False)
    args = tmp_path, panels, "d1536", 64
    raw = fit(*args)
    pending = fit(*args, mean=True)
    pooled = pending.outcomes["book_code"]["raw"]
    assert pooled == raw.outcomes["book_code"]["raw"] and pooled.actual is None
    assert pooled.decomposition["d1536"].gain_change is None
    # The pooled book gain is positive even though one title is harmed.
    book = pending.outcomes["book"]["raw"].decomposition["d1536"]
    assert (book.parent_useful.value, book.parent_harm.value) == pytest.approx((0.009, 0.0035))
    excess = pooled.excess_parent_harm
    assert (excess.low, excess.value, excess.high) == pytest.approx((0, 0.010, 0.016))
    assert {k: v["G64"].value for k, v in pooled.prediction.items()} == pytest.approx(
        {"zero": 0, "donor_mean": 0.00525, "half_recovery": 0.01025, "full_recovery": 0.01525}
    )
    expected = {"4k": 0.001, "64k": 0.002, "full": -0.00825, "G4": 0.00925, "G64": 0.01025}
    assert {m: v.value for m, v in pooled.prediction["half_recovery"].items()} == pytest.approx(expected)

    trial("d1536", 64, 14)
    checked = fit(*args, mean=True, verify=True)
    _, _, draws = paired_effects(*args, mean=True, include_cut=False, token_counts={})
    for domain, methods in checked.outcomes.items():
        for method, result in methods.items():
            assert result.prediction == pending.outcomes[domain][method].prediction
            assert result.max_absolute_error["half_recovery"].high == pytest.approx(0, abs=1e-14)
            reference = _summary(draws[domain][f"{method}_full_minus_parent"])
            for m in METRICS:
                got = result.actual[m]
                ref = reference[m]
                assert (got.low, got.value, got.high) == pytest.approx((ref.low, ref.value, ref.high), abs=1e-14)
    verified = checked.outcomes["book_code"]["raw"]
    change = verified.decomposition["d1536"]
    assert change.useful_change.value == pytest.approx(0.0015)
    assert change.harm_reduction.value == pytest.approx(0.00875)
    assert change.gain_change.value == pytest.approx(0.01025)
    assert verified.advantage_over_donor_mean["half_recovery"].value == pytest.approx(0.005)


def test_128_uses_only_d1536_and_keeps_the_correction_signed_when_recipient_is_less_harmed(tmp_path):
    panels, trial = _panel(tmp_path, "b262")
    trial("d1536", 128, 10)
    trial("d2048", 128, 2, post=False)
    result = fit(tmp_path, panels, "d2048", 128, mean=True)
    raw = result.outcomes["book"]["raw"]
    assert raw.excess_parent_harm.value == pytest.approx(-0.002)
    assert raw.prediction["half_recovery"]["G64"].value == pytest.approx(0.00175)


def test_even_unverified_recipient_parent_must_match_donor_inputs_and_pinned_identity(tmp_path):
    panels, trial = _panel(tmp_path, "fresh")
    trial("d768", 64, 4)
    trial("d1024", 64, 8, post=False)
    path = tmp_path / "cg169-fresh262-d1024-65dir-a.jsonl"
    original = path.read_text()
    path.write_text(original.replace(DIRECT_65K["d1024"][0], "other-parent"))
    with pytest.raises(ValueError, match="Unexpected model"):
        fit(tmp_path, panels, "d1024", 64)
    rows = [json.loads(line) for line in original.splitlines()]
    next(row for row in rows if row["condition"] == "64k")["prompt_hash"] = "changed"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        fit(tmp_path, panels, "d1024", 64)
