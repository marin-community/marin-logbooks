# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS
from .repeat_262 import _checkpoint
from .split_effect import compare
from .split_plan import REVERSE_PILOTS, SPLIT_PILOTS, reverse_offsets
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel


def _panel(root, tag, size, target, matched, *, split_digest="split", reverse=False):
    directory = root / tag
    directory.mkdir()
    source = "code" if tag in ("project262", "fresh262") else "book"
    scale = 3 if source == "code" else 1
    caps = {cap: [1] for cap in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
    raw, corpus = ordinary_panel(directory, [(source, "a", "x" * scale, caps), (source, "b", "éx" * scale, caps)])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    delta = {"4k": 0.0004, "16k": 0.00036, "32k": 0.0014, "64k": -0.0002, "128k": -0.0006, "full": -0.0016 * scale}
    origin = DIRECT_65K[size][1]
    full = (8, 16, 32, 64) if target == 64 else (16, 32, 64, 128)
    split = (4, 8, 16, 32) if target == 64 else (8, 16, 32, 64)
    switch = matched[-2]
    runs = [
        ("262x16dir", PILOTS[size], origin, full, 1, "full"),
        ("65matched", MATCHED_PILOTS[size], origin, matched, 0, "matched"),
        ("262x16split", SPLIT_PILOTS[size, target], origin + switch, split, 0.5, split_digest),
    ]
    if reverse:
        runs.append(("262x16reverse", REVERSE_PILOTS[size], origin + 32, reverse_offsets(size), 0.5, "reverse"))
    for stem, pilot, start, steps, fraction, digest in runs:
        sources = tuple(Endpoint(_checkpoint(f"grug/{pilot}", start + t), digest, "master_params") for t in steps)
        variants = {"": {"checkpoint": sources[-1].path}, "mean": TemporalMean(sources).metadata()}
        if stem in ("262x16split", "262x16reverse"):
            prefix_run, prefix_steps, prefix_digest = MATCHED_PILOTS[size], matched, "matched"
            if stem == "262x16reverse":
                prefix_run, prefix_steps, prefix_digest = PILOTS[size], full, "full"
            prefix = tuple(
                Endpoint(_checkpoint(f"grug/{prefix_run}", origin + t), prefix_digest, "master_params")
                for t in prefix_steps[:3]
            )
            variants["alignedmean"] = TemporalMean((*prefix, sources[-1])).metadata()
        for label, metadata in variants.items():
            path = root / f"cg169-{tag}-{size}-{stem}{label}-u{target}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if fraction == 0.5 else rows:
                    level = (0.9 if row["uid"] == "a" else 0.5) - (0.1 if label else 0)
                    level += fraction * delta[row["condition"]] * (0.5 if label else 1)
                    if fraction == 0.5 and row["condition"] == "full":
                        shifts = {"": 0.0001, "mean": -0.00005, "alignedmean": 0.00005}
                        if stem == "262x16reverse":
                            shifts = {"": -0.0001, "mean": -0.00015, "alignedmean": 0.00015}
                        level += scale * shifts[label]
                    item = dict(
                        row,
                        bits=row["n_bytes"] * level,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        **metadata,
                    )
                    del item["token_bits"]
                    stream.write(json.dumps(item) + "\n")
    return Panel(corpus, rows[0]["dataset_hash"])


@pytest.mark.parametrize(
    ("size", "target", "matched", "equivalent"),
    [
        ("d768", 64, (21, 42, 83, 166), 246.661338758113 * 64 / 95),
        ("d1024", 64, (21, 42, 85, 170), 169.722209228507),
        ("d1536", 64, (20, 41, 82, 164), 327.248134504581 / 2),
        ("d1536", 128, (41, 82, 164, 327), 327.248134504581),
        ("d2048", 64, (19, 38, 76, 153), 305.439814269612 / 2),
        ("d2048", 128, (38, 76, 153, 305), 305.439814269612),
    ],
)
def test_split_start_and_both_mean_windows_at_rounded_half_budget(tmp_path, size, target, matched, equivalent):
    panels = {"b262": _panel(tmp_path, "b262", size, target, matched)}
    result = compare(tmp_path, panels, size, target, mean=True, verify=True)
    assert result.split_over_full_flops == pytest.approx(0.5 + matched[-2] / equivalent, rel=1e-12)
    assert result.split_over_matched_flops == pytest.approx((matched[-2] + equivalent / 2) / matched[-1], rel=1e-12)
    assert result.split_mean_window == ((4, 8, 16, 32) if target == 64 else (8, 16, 32, 64))
    assert result.handoff_checkpoint.endswith(f"/step-{DIRECT_65K[size][1] + matched[-2]}")
    raw = result.by_source["book"]["raw"]
    assert set(raw.forecast["midpoint"]) == {"4k", "64k", "full", "G4", "G64"}
    assert raw.forecast["midpoint"]["full"].value == pytest.approx(-0.0008)
    assert raw.split_minus_matched["full"].value == pytest.approx(-0.0007)
    assert result.by_source["book"]["mean"].split_minus_matched["full"].value == pytest.approx(-0.00045)

    aligned = compare(tmp_path, panels, size, target, aligned=True, verify=True)
    assert aligned.by_source["book"]["raw"] == raw
    assert aligned.split_mean_window == tuple(
        DIRECT_65K[size][1] + offset for offset in (*matched[:3], matched[2] + target // 2)
    )
    sensitivity = aligned.by_source["book"]["aligned"]
    assert sensitivity.forecast == result.by_source["book"]["mean"].forecast
    assert sensitivity.split_minus_matched["full"].value == pytest.approx(-0.00035)
    assert aligned.checkpoints["mean_split"] != result.checkpoints["mean_split"]


@pytest.mark.parametrize("tags", [("crossbooks262", "project262"), ("newbooks262", "fresh262")])
def test_paired_max_errors_are_computed_after_equal_source_averaging(tmp_path, tags):
    panels = {tag: _panel(tmp_path, tag, "d1024", 64, (21, 42, 85, 170)) for tag in tags}
    result = compare(tmp_path, panels, "d1024", 64, mean=True, verify=True)
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        raw, mean = (result.by_source[source][key] for key in ("raw", "mean"))
        assert raw.joint["split_minus_matched"].pass_fraction == 1
        assert not raw.joint["split_minus_full"].passed
        assert raw.split_minus_full["full"].value == pytest.approx(0.0009 * scale)
        assert raw.split_minus_matched["G64"].low == pytest.approx(0.0007 * scale - 0.0001)
        assert raw.error["midpoint"]["full"].high == pytest.approx(-0.0001 * scale)
        assert mean.error["midpoint"]["full"].low == pytest.approx(0.00005 * scale)
        assert raw.max_absolute_error["midpoint"].value == pytest.approx(0.0001 * scale)
        for hold, factor in (("hold_full", 0.0008), ("hold_matched", 0.0006)):
            gap = raw.midpoint_minus_hold_max_error[hold]
            assert (gap.low, gap.value, gap.high) == pytest.approx((-0.0002 - factor * scale,) * 3, abs=1e-14)


def test_forecast_is_locked_without_access_to_split_files_and_raw_ignores_the_mean(tmp_path):
    panels = {"b262": _panel(tmp_path, "b262", "d768", 64, (21, 42, 83, 166))}
    raw = tmp_path / "cg169-b262-d768-262x16split-u64-a.jsonl"
    mean = tmp_path / "cg169-b262-d768-262x16splitmean-u64-a.jsonl"
    original, averaged = raw.read_text(), mean.read_text()
    raw.unlink()
    mean.unlink()
    locked = compare(tmp_path, panels, "d768", 64, mean=True)
    assert locked.by_source["book"]["raw"].split_minus_matched is None
    assert not locked.by_source["book"]["mean"].error
    raw.write_text(original)
    verified = compare(tmp_path, panels, "d768", 64, verify=True)
    assert verified.by_source["book"]["raw"].forecast == locked.by_source["book"]["raw"].forecast
    # Moving an early donor one step keeps the last checkpoint unchanged.
    mean.write_text(averaged.replace("step-11763", "step-11764"))
    with pytest.raises(ValueError, match="four-save window"):
        compare(tmp_path, panels, "d768", 64, mean=True, verify=True)


def test_16k_guard_uses_the_same_pooled_documents_and_rejects_prompt_drift(tmp_path):
    panels = {tag: _panel(tmp_path, tag, "d768", 64, (21, 42, 83, 166)) for tag in ("newbooks262", "fresh262")}
    path = tmp_path / "cg169-newbooks262-d768-262x16split-u64-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["condition"] == "16k":
            row["bits"] += row["n_bytes"] * (0.00056 if row["uid"] == "a" else -0.00004)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = compare(tmp_path, panels, "d768", 64, verify=True)
    book = result.by_source["book"]["raw"]
    assert book.split_minus_matched["16k"].value == pytest.approx(0.00029)
    assert book.joint["split_minus_matched"].passed
    # Only the draw repeating the one-byte document twice violates the guard.
    assert book.joint["split_minus_matched"].pass_fraction == pytest.approx(0.75, abs=0.03)
    assert result.by_source["book_code"]["raw"].joint["split_minus_matched"].pass_fraction == 1
    rows[-1]["prompt_hash"] = "changed"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, "d768", 64, verify=True)


def test_split_manifests_must_agree_across_sources(tmp_path):
    panels = {
        tag: _panel(tmp_path, tag, "d1536", 128, (41, 82, 164, 327), split_digest=tag)
        for tag in ("crossbooks262", "project262")
    }
    with pytest.raises(ValueError, match="across sources"):
        compare(tmp_path, panels, "d1536", 128, mean=True, verify=True)


def test_aligned_forecast_does_not_read_split_scores_and_rejects_late_mean_substitution(tmp_path):
    panels = {tag: _panel(tmp_path, tag, "d768", 64, (21, 42, 83, 166)) for tag in ("crossbooks262", "project262")}
    late = tmp_path / "cg169-project262-d768-262x16splitmean-u64-a.jsonl"
    aligned = tmp_path / "cg169-project262-d768-262x16splitalignedmean-u64-a.jsonl"
    aligned.write_bytes(late.read_bytes())
    forecast = compare(tmp_path, panels, "d768", 64, aligned=True)
    frozen = compare(tmp_path, panels, "d768", 64, mean=True, verify=True)
    assert forecast.by_source["book_code"]["aligned"].forecast == frozen.by_source["book_code"]["mean"].forecast
    with pytest.raises(ValueError, match="four-save window"):
        compare(tmp_path, panels, "d768", 64, aligned=True, verify=True)


def test_valid_aligned_mean_must_share_the_three_exact_matched_manifests(tmp_path):
    panels = {"b262": _panel(tmp_path, "b262", "d1536", 128, (41, 82, 164, 327))}
    path = tmp_path / "cg169-b262-d1536-262x16splitalignedmean-u128-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    donors = rows[0]["temporal_sources"]
    donors[2]["metadata_digest"] = "different-handoff"
    metadata = TemporalMean(tuple(Endpoint(**s) for s in donors)).metadata()
    path.write_text("".join(json.dumps(dict(row, **metadata)) + "\n" for row in rows))
    with pytest.raises(ValueError, match="shared donor"):
        compare(tmp_path, panels, "d1536", 128, aligned=True, verify=True)


@pytest.mark.parametrize(
    "size,matched,first",
    [
        ("d768", (21, 42, 83, 166), 10),
        ("d1024", (21, 42, 85, 170), 11),
        ("d1536", (20, 41, 82, 164), 10),
        ("d2048", (19, 38, 76, 153), 10),
    ],
)
def test_reverse_prediction_copies_same_window_forward_and_preserves_cost(tmp_path, size, matched, first):
    panels = {"b262": _panel(tmp_path, "b262", size, 64, matched, reverse=True)}
    origin = DIRECT_65K[size][1]
    forward = compare(tmp_path, panels, size, 64, mean=True, verify=True)
    reverse = compare(tmp_path, panels, size, 64, mean=True, reverse=True, verify=True)
    assert reverse.split_flops == forward.split_flops
    assert reverse.handoff_checkpoint == _checkpoint(f"grug/{PILOTS[size]}", origin + 32)
    assert reverse.split_mean_window == (first, *matched[:3])
    for method, gain in (("raw", 0.0002), ("mean", 0.0001)):
        result = reverse.by_source["book"][method]
        assert result.forecast["forward"] == forward.by_source["book"][method].split_minus_matched
        assert result.reverse_minus_forward["full"].value == pytest.approx(-gain)
        assert result.reverse_minus_forward["G64"].low == pytest.approx(gain)
        assert result.error["forward"]["full"].value == pytest.approx(gain)
        assert result.joint["reverse_minus_forward"].pass_fraction == 1
    aligned = compare(tmp_path, panels, size, 64, aligned=True, reverse=True, verify=True)
    assert aligned.split_mean_window == (origin + 8, origin + 16, origin + 32, origin + 32 + matched[2])
    assert aligned.by_source["book"]["raw"] == reverse.by_source["book"]["raw"]
    result = aligned.by_source["book"]["aligned"]
    assert result.forecast["forward"]["full"].value == pytest.approx(-0.00035)
    assert result.reverse_minus_forward["full"].high == pytest.approx(0.0001)
    assert result.reverse_minus_midpoint["full"].value == pytest.approx(0.00015)
    assert result.reverse_minus_matched["full"].value == pytest.approx(-0.00025)
    assert not result.joint["reverse_minus_forward"].passed
    assert result.joint["reverse_minus_matched"].passed
    assert result.forward_minus_baseline_max_error["midpoint"].value == pytest.approx(-0.00005)


def test_reverse_forecast_excludes_reverse_data_then_checks_shared_direct_manifests(tmp_path):
    panels = {
        tag: _panel(tmp_path, tag, "d768", 64, (21, 42, 83, 166), reverse=True)
        for tag in ("crossbooks262", "project262")
    }
    path = tmp_path / "cg169-project262-d768-262x16reversealignedmean-u64-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    donors = rows[0]["temporal_sources"]
    donors[2]["metadata_digest"] = "wrong-direct-handoff"
    metadata = TemporalMean(tuple(Endpoint(**s) for s in donors)).metadata()
    path.write_text("".join(json.dumps(dict(row, **metadata)) + "\n" for row in rows))
    raw = tmp_path / "cg169-project262-d768-262x16reverse-u64-a.jsonl"
    original = raw.read_bytes()
    raw.write_bytes((tmp_path / "cg169-project262-d768-262x16split-u64-a.jsonl").read_bytes())
    forecast = compare(tmp_path, panels, "d768", 64, reverse=True, aligned=True)
    assert "raw_reverse" not in forecast.checkpoints
    assert forecast.by_source["book_code"]["aligned"].reverse_minus_forward is None
    with pytest.raises(ValueError, match="Unexpected model"):
        compare(tmp_path, panels, "d768", 64, reverse=True, verify=True)
    raw.write_bytes(original)
    result = compare(tmp_path, panels, "d768", 64, reverse=True, verify=True)
    for source, factor in (("book", 1), ("code", 3), ("book_code", 2)):
        actual = result.by_source[source]["raw"]
        assert actual.forecast == forecast.by_source[source]["raw"].forecast
        assert actual.reverse_minus_forward["full"].low == pytest.approx(-0.0002 * factor)
    with pytest.raises(ValueError, match="shared donor"):
        compare(tmp_path, panels, "d768", 64, aligned=True, reverse=True, verify=True)
