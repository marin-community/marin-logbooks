# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import MATCHED_PILOTS
from .paired_control import compare
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX

DELTA = {"4k": 0.0004, "16k": 0.0002, "32k": -0.0001, "64k": -0.0002, "128k": -0.0004, "full": -0.0008}


def _panel(root, tag, size, target, matched, *, digest="matched"):
    directory = root / tag
    directory.mkdir()
    source = "code" if tag in ("project262", "fresh262") else "book"
    scale = 3 if source == "code" else 1
    caps = {cap: [1] for cap in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
    docs = [(source, "a", "x" * scale, caps), (source, "b", "éx" * scale, caps)]
    raw, corpus = ordinary_panel(directory, docs)
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    parent, start = DIRECT_65K[size]

    def checkpoint(run, step):
        return f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + step}"

    def write(name, metadata, factor, *, switched=False):
        path = root / f"cg169-{tag}-{size}-{name}-a.jsonl"
        with path.open("w") as stream:
            for row in reversed(rows) if switched else rows:
                # Different document ranks in each source detect accidental cross-source pairing.
                a = row["uid"] == "a"
                drift = (0.004 if a else 0) if source == "book" else (0 if a else 0.004)
                cost = drift + (DELTA[row["condition"]] if switched else 0)
                level = (0.9 if a else 0.5) + factor * scale * cost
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

    write("65dir", {"checkpoint": checkpoint(parent, 0)}, 0)
    full = (8, 16, 32, 64) if target == 64 else (16, 32, 64, 128)
    for name, pilot, steps, fingerprint in (
        ("262x16dir", PILOTS[size], full, "direct"),
        ("65matched", MATCHED_PILOTS[size], matched, digest),
    ):
        sources = tuple(Endpoint(checkpoint(f"grug/{pilot}", t), fingerprint, "master_params") for t in steps)
        switched = name == "262x16dir"
        write(f"{name}-u{target}", {"checkpoint": sources[-1].path}, 1, switched=switched)
        write(f"{name}mean-u{target}", TemporalMean(sources).metadata(), 2, switched=switched)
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
def test_original_books_match_physical_saves_and_nearest_compute_at_each_width(
    tmp_path, size, target, matched, equivalent
):
    panel = _panel(tmp_path, "b262", size, target, matched)
    result = compare(tmp_path, {"b262": panel}, size, target, mean=True)
    assert result.matched_over_full_flops == pytest.approx(matched[-1] / equivalent, rel=1e-12)
    assert result.matched_mean_window == matched
    assert result.matched_updates == matched[-1]
    assert result.levels["book"]["parent"]["full"].value == pytest.approx(0.6)
    effects = result.outcomes["book"]
    assert set(effects["raw_full_minus_matched"]) == {"4k", "64k", "full", "G4", "G64"}
    assert effects["mean_full_minus_parent"]["full"].value == pytest.approx(0.0004)
    assert effects["mean_matched_minus_parent"]["full"].value == pytest.approx(0.002)


@pytest.mark.parametrize("tags", [("crossbooks262", "project262"), ("newbooks262", "fresh262")])
def test_every_cap_is_paired_and_domains_are_weighted_equally(tmp_path, tags):
    panels = {tag: _panel(tmp_path, tag, "d2048", 128, (38, 76, 153, 305)) for tag in tags}
    result = compare(tmp_path, panels, "d2048", 128, mean=True)
    expected = dict(DELTA, G4=0.0012, G64=0.0006)
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        for method, factor in (("raw", scale), ("mean", 2 * scale)):
            effects = result.outcomes[source][f"{method}_full_minus_matched"]
            for metric, change in expected.items():
                delta = effects[metric]
                assert (delta.value, delta.low, delta.high) == pytest.approx((change * factor,) * 3, abs=1e-14)
    # Each extreme has probability 1/16 under independent two-document source draws.
    pooled = result.outcomes["book_code"]["raw_matched_minus_parent"]["32k"]
    assert (pooled.low, pooled.value, pooled.high) == pytest.approx((0, 0.005, 0.008))

    path = tmp_path / f"cg169-{tags[1]}-d2048-65matched-u128-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(r for r in rows if r["condition"] == "128k")["prompt_hash"] = "changed"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, "d2048", 128)


def test_raw_ignores_means_but_averaged_checkpoint_identity_must_match_across_sources(tmp_path):
    panels = {
        tag: _panel(tmp_path, tag, "d768", 64, (21, 42, 83, 166), digest=tag) for tag in ("crossbooks262", "project262")
    }
    raw = compare(tmp_path, panels, "d768", 64)
    assert raw.outcomes["book_code"]["raw_full_minus_matched"]["full"].value == pytest.approx(-0.0016)
    with pytest.raises(ValueError, match="mean metadata"):
        compare(tmp_path, panels, "d768", 64, mean=True)


def test_matched_scores_need_the_rounded_save_and_unchanged_262k_inference(tmp_path):
    panels = {"b262": _panel(tmp_path, "b262", "d1536", 64, (20, 41, 82, 164))}
    path = tmp_path / "cg169-b262-d1536-65matched-u64-a.jsonl"
    original = path.read_text()
    for old, new in [
        ("step-92595", "step-92596"),
        (MATCHED_PILOTS["d1536"], PILOTS["d1536"]),
        ("ctx262k", "ctx65k"),
        ('"qk": 1.48', '"qk": 1.66'),
        ('"n_tokens": 1', '"n_tokens": 2'),
    ]:
        path.write_text(original.replace(old, new))
        with pytest.raises(ValueError):
            compare(tmp_path, panels, "d1536", 64)
