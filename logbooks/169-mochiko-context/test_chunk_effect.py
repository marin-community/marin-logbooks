# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .chunk_boundary import CUT_PILOTS
from .chunk_effect import compare
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX


def _panel(root, tag, size, target, *, window=(), cut_digest="chunk"):
    directory = root / tag
    directory.mkdir(exist_ok=True)
    source = "code" if tag in ("project262", "fresh262") else "book"
    scale = 3 if source == "code" else 1
    caps = {view: [1] for view in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
    docs = [(source, "a", "x" * scale, caps), (source, "b", "xé" * scale, caps)]
    path, corpus = ordinary_panel(directory, docs)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    parent, start = DIRECT_65K[size]

    def checkpoint(run, t):
        return f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + t}"

    def write(label, metadata, *, multiplier=0, full=False):
        with (root / f"cg169-{tag}-{size}-{label}-a.jsonl").open("w") as stream:
            for item in reversed(rows) if full else rows:
                uid, cap = item["uid"], item["condition"]
                # Opposite document ranks expose accidental sharing of draws across sources.
                drift = {"a": 7, "b": 3} if source == "code" else {"a": 1, "b": 5}
                cost = 0.001 * drift[uid] - {"64k": 0.001, "full": 0.003}.get(cap, 0)
                if full:
                    cost += {"4k": 0.0001, "64k": -0.0002, "full": -0.0009}.get(cap, 0)
                level = (0.9 if uid == "a" else 0.5) + scale * multiplier * cost
                row = dict(
                    item,
                    bits=item["n_bytes"] * level,
                    size=size,
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16_384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                    **metadata,
                )
                del row["token_bits"]
                stream.write(json.dumps(row) + "\n")

    write("65dir", {"checkpoint": checkpoint(parent, 0)})
    for tag_id, run in (("dir", PILOTS[size]), ("chunk", CUT_PILOTS[size])):
        full = tag_id == "dir"
        pilot = f"grug/{run}"
        write(f"262x16{tag_id}-u{target}", {"checkpoint": checkpoint(pilot, target)}, multiplier=1, full=full)
        if window:
            digest = "direct" if full else cut_digest
            endpoints = tuple(Endpoint(checkpoint(pilot, t), digest, "master_params") for t in window)
            write(f"262x16{tag_id}mean-u{target}", TemporalMean(endpoints).metadata(), multiplier=2, full=full)
    return Panel(corpus, rows[0]["dataset_hash"])


@pytest.mark.parametrize(
    ("size", "target", "window", "tags"),
    [
        ("d1024", 64, (8, 16, 32, 64), ("crossbooks262", "project262")),
        ("d1536", 128, (16, 32, 64, 128), ("newbooks262", "fresh262")),
        ("d2048", 128, (16, 32, 64, 128), ("crossbooks262", "project262")),
    ],
)
def test_paired_changes_pool_target_bytes_and_draw_sources_independently(tmp_path, size, target, window, tags):
    panels = {tag: _panel(tmp_path, tag, size, target, window=window) for tag in tags}
    result = compare(tmp_path, panels, size, target, mean=True)
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        effects = result.outcomes[source]
        for method, factor in (("raw", scale), ("mean", 2 * scale)):
            effect = effects[f"{method}_full_minus_cut"]
            expected = {"4k": 0.0001, "64k": -0.0002, "full": -0.0009, "G4": 0.001, "G64": 0.0007}
            for metric, change in expected.items():
                delta = effect[metric]
                assert (delta.value, delta.low, delta.high) == pytest.approx((change * factor,) * 3, abs=1e-14)
            reset = effects[f"{method}_cut_minus_parent"]
            assert reset["4k"].value == pytest.approx(0.004 * factor)
            assert reset["full"].value == pytest.approx(0.001 * factor)
            assert reset["G64"].low == pytest.approx(0.002 * factor)
            assert reset["G64"].high == pytest.approx(0.002 * factor)
            assert effects[f"{method}_full_minus_parent"]["full"].value == pytest.approx(0.0001 * factor)
    # Each extreme has probability 1/16 with independent book and code draws.
    pooled = result.outcomes["book_code"]["raw_cut_minus_parent"]["4k"]
    assert (pooled.low, pooled.high) == pytest.approx((0.005, 0.013))


def test_raw_comparison_ignores_unrequested_means_but_cross_panel_mean_requires_the_same_checkpoint(tmp_path):
    panels = {
        tag: _panel(tmp_path, tag, "d768", 64, window=(8, 16, 32, 64), cut_digest=tag)
        for tag in ("crossbooks262", "project262")
    }
    raw = compare(tmp_path, panels, "d768", 64)
    assert raw.outcomes["book"]["raw_full_minus_cut"]["G64"].value == pytest.approx(0.0007)
    with pytest.raises(ValueError, match="mean metadata"):
        compare(tmp_path, panels, "d768", 64, mean=True)


def test_original_books_at_an_interior_save_require_identical_history_and_the_cut_artifact(tmp_path):
    panels = {"b262": _panel(tmp_path, "b262", "d1536", 64)}
    args = tmp_path, panels, "d1536", 64
    result = compare(*args)
    assert result.outcomes["book"]["raw_cut_minus_parent"]["G4"].value == pytest.approx(0.003)
    path = tmp_path / "cg169-b262-d1536-262x16chunk-u64-a.jsonl"
    original = path.read_text()
    for old, new, message in [
        (CUT_PILOTS["d1536"], PILOTS["d1536"], "Unexpected model"),
        ('"qk": 1.48', '"qk": 1.66', "Unexpected model"),
        ('"n_tokens": 1', '"n_tokens": 2', "Changed tokenization"),
    ]:
        path.write_text(original.replace(old, new))
        with pytest.raises(ValueError, match=message):
            compare(*args)
    rows = [json.loads(line) for line in original.splitlines()]
    rows[0]["prompt_hash"] = "different"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(*args)
