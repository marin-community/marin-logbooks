# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from . import opportunity_262
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .long_transfer import EXTENSIONS
from .repeat_262 import compare
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX

ORIGINS = {"d768": 256, "d1024": 512, "d1536": 1664, "d2048": 4096}
EARLY = (8, 16, 32, 64)
MIDDLE = (16, 32, 64, 128)


@pytest.fixture
def archive(tmp_path):
    panels, templates = {}, {}
    for tag in ("b262", "crossbooks262", "project262", "newbooks262", "fresh262"):
        source = "code" if tag in ("project262", "fresh262") else "book"
        directory = tmp_path / tag
        directory.mkdir()
        caps = {cap: [1] for cap in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
        # Source byte totals differ by a factor of two.
        scale = 2 if source == "code" else 1
        docs = [(source, str(i), text * scale, caps) for i, text in enumerate(("x", "yé"))]
        path, corpus = ordinary_panel(directory, docs)
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(tag, size, target, at, controls, window=(), digest="metadata"):
        parent, start = DIRECT_65K[size]
        pilot = "grug/" + PILOTS[size]

        def checkpoint(run, offset):
            return f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + offset}"

        def write(key, updates, metadata, adjustment=0.0):
            path = tmp_path / f"cg169-{tag}-{size}-{key}-a.jsonl"
            with path.open("w") as stream:
                rows = templates[tag]
                for row in reversed(rows) if adjustment else rows:
                    n = row["n_bytes"]
                    code = row["source"] == "code"
                    factor = (1.3 if n <= 2 else 0.9) * (3 if code else 1)
                    slope = {"4k": 1, "16k": 2, "64k": 3, "full": 5}.get(row["condition"], 1)
                    # The shared heterogeneous learning curve cancels in a paired cost match.
                    drift = factor * updates / 100_000 + adjustment * (3 if code else 1)
                    item = dict(
                        row,
                        bits=n * (0.9 + slope * drift),
                        stage="ctx262k",
                        size=size,
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                        **metadata,
                    )
                    stream.write(json.dumps(item) + "\n")
            return path

        write("65dir", 0, {"checkpoint": checkpoint(parent, 0)})
        for step in controls:
            run = parent
            if (size == "d1024" and step > 768) or size == "d2048":
                run = "grug/" + EXTENSIONS[size]
            offset = step - ORIGINS[size]
            write(f"65dir-u{step}", offset, {"checkpoint": checkpoint(run, offset)})
        raw = write(f"262x16dir-u{target}", at, {"checkpoint": checkpoint(pilot, target)}, -0.0001)
        if not window:
            return raw
        endpoints = tuple(Endpoint(checkpoint(pilot, t), digest, "master_params") for t in window)
        return write(f"262x16dirmean-u{target}", at, TemporalMean(endpoints).metadata(), -0.0004)

    return panels, save


@pytest.mark.parametrize(
    ("size", "target", "at", "controls", "window"),
    [
        ("d768", 64, 246.661338758113 * 64 / 95, (384, 512), EARLY),
        ("d768", 95, 246.661338758113, (384, 512), ()),
        ("d1024", 64, 169.722209228507, (768,), EARLY),
        ("d1024", 128, 339.444418457015, (768, 896), ()),
        ("d1536", 128, 327.248134504581, (1792, 2048), MIDDLE),
        ("d2048", 128, 305.439814269612, (4352, 4608), MIDDLE),
    ],
)
def test_original_books_match_registered_compute_control_without_extra_scores(
    tmp_path, archive, size, target, at, controls, window
):
    panels, save = archive
    save("b262", size, target, at, controls, window)
    panel = panels["b262"]
    reference = opportunity_262.compare(tmp_path, panel, size, target, match_flops=True)
    result = compare(tmp_path, {"b262": panel}, size, target, mean=bool(window))
    book = result.outcomes["book"]
    assert result.control.cost == reference.cost
    assert result.control.upper_weight == reference.upper_weight
    assert book["raw_minus_parent"] == reference.change_262k
    assert book["raw_minus_control"] == reference.equal_budget.final_262k_minus_65k
    if window:
        assert book["mean_minus_control"]["G64"].value == pytest.approx(0.0008)
        assert book["mean_minus_parent"]["4k"].value == pytest.approx(at / 100_000 - 0.0004)
        assert book["mean_minus_raw"]["full"].value == pytest.approx(-0.0015)


@pytest.mark.parametrize(("book", "code"), [("crossbooks262", "project262"), ("newbooks262", "fresh262")])
def test_cross_panel_contrasts_pair_draws_across_caps_and_give_sources_equal_weight(tmp_path, archive, book, code):
    inputs, save = archive
    panels = {book: inputs[book], code: inputs[code]}
    for tag in panels:
        save(tag, "d1024", 64, 169.722209228507, (768,), EARLY)
    result = compare(tmp_path, panels, "d1024", 64, mean=True)
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        rows = result.outcomes[source]
        assert rows["raw_minus_parent"]["full"].low < rows["raw_minus_parent"]["full"].high
        assert rows["mean_minus_raw"]["16k"].value == pytest.approx(-0.0006 * scale)
        for key, change in {
            "4k": -0.0004,
            "16k": -0.0008,
            "64k": -0.0012,
            "full": -0.002,
            "G4": 0.0016,
            "G64": 0.0008,
        }.items():
            delta = rows["mean_minus_control"][key]
            assert (delta.value, delta.low, delta.high) == pytest.approx((change * scale,) * 3, abs=1e-14)

    save(code, "d1024", 64, 169.722209228507, (768,), EARLY, digest="different")
    with pytest.raises(ValueError, match="temporal mean"):
        compare(tmp_path, panels, "d1024", 64, mean=True)


def test_unavailable_flop_control_preserves_within_run_changes_without_extrapolation(tmp_path, archive):
    panels, save = archive
    args = tmp_path, {"b262": panels["b262"]}, "d1024", 254
    save("b262", "d1024", 254, 254, (), (32, 64, 128, 254))
    result = compare(*args, mean=True)
    assert result.control.status == "unavailable"
    assert set(result.outcomes["book"]) == {"mean_minus_raw", "mean_minus_parent", "raw_minus_parent"}
    save("b262", "d1024", 254, 254, (768,))
    tokens = compare(*args, match="tokens")
    assert tokens.control.cost.mode == "tokens"
    assert tokens.control.upper_weight == pytest.approx(254 / 256)
    assert tokens.outcomes["book"]["raw_minus_control"]["full"].value == pytest.approx(-0.0005)


def test_sealed_and_wrong_windows_and_exact_token_match(tmp_path, archive):
    panels, save = archive
    args = tmp_path, {"b262": panels["b262"]}, "d1536", 128
    save("b262", "d1536", 128, 128, (1792,), (8, 32, 64, 128))
    result = compare(*args, match="tokens")
    assert result.control.status == "exact"
    assert result.outcomes["book"]["raw_minus_control"]["4k"].value == pytest.approx(-0.0001)
    with pytest.raises(ValueError, match="four-save window"):
        compare(*args, mean=True, match="none")


def test_wrong_65k_continuation_is_checked_only_when_requested(tmp_path, archive):
    panels, save = archive
    args = tmp_path, {"b262": panels["b262"]}, "d1024", 128
    save("b262", "d1024", 128, 128, (768, 896))
    late = tmp_path / "cg169-b262-d1024-65dir-u896-a.jsonl"
    late.write_text(late.read_text().replace(EXTENSIONS["d1024"], DIRECT_65K["d1024"][0].removeprefix("grug/")))
    assert compare(*args, match="tokens").control.saves_65k == (512, 768)
    with pytest.raises(ValueError, match="Unexpected model"):
        compare(*args)
