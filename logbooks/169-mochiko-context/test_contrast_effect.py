# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from .chunk_boundary import CUT_PILOTS
from .contrast_effect import compare
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .history_contrast import HistoryContrast
from .history_transfer import HistoryTransfer
from .interpolate import Endpoint
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import MATCHED_PILOTS
from .repeat_262 import _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _panel(root, tag, size, target, strength, *, mismatch=None, matched=(), digest="v1", anchor=None):
    directory = root / tag
    directory.mkdir()
    source = "code" if tag in ("project262", "fresh262") else "book"
    scale = 3 if source == "code" else 1
    caps = {cap: [1] for cap in (DEFAULT_CAPS if tag == "b262" else HISTORY_GRID)}
    raw, corpus = ordinary_panel(directory, [(source, "a", "x" * scale, caps), (source, "b", "éx" * scale, caps)])
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    parent, start = DIRECT_65K[size]
    window = (8, 16, 32, 64) if target == 64 else (16, 32, 64, 128)

    def write(name, metadata, shift=0.0, *, contrast=False):
        path = root / f"cg169-{tag}-{size}-{name}-a.jsonl"
        with path.open("w") as stream:
            for row in reversed(rows) if contrast else rows:
                a = row["uid"] == "a"
                change = {
                    "4k": 0.0001,
                    "16k": 0.00074 if a else 0.00014,
                    "32k": 0.001,
                    "64k": -0.0002,
                    "128k": -0.0005,
                    "full": -0.001 * scale,
                }
                bpb = (0.9 if a else 0.5) + (change[row["condition"]] if contrast else shift)
                item = dict(
                    row,
                    bits=bpb * row["n_bytes"],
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

    def mean(pilot, steps):
        return TemporalMean(
            tuple(Endpoint(_checkpoint(f"grug/{pilot}", start + t), digest, "master_params") for t in steps)
        )

    write("65dir", {"checkpoint": _checkpoint(parent, start)}, 0.0002)
    full, cut = mean(PILOTS[size], window), mean(CUT_PILOTS[size], window)
    write(f"262x16dirmean-u{target}", full.metadata())
    if anchor != "matched":
        write(f"262x16chunkmean-u{target}", cut.metadata(), 0.0004)
    control = mean(MATCHED_PILOTS[size], matched) if matched else None
    if control is not None:
        write(f"65matchedmean-u{target}", control.metadata(), -0.0003)
    if anchor is None:
        variant = HistoryContrast(full, cut, strength)
        name = f"contrast-u{target}"
    else:
        assert control is not None
        variant = HistoryTransfer(full, control, cut if anchor == "cut" else None, strength)
        name = f"transfer-u{target}-{anchor}"
    if mismatch:
        sources = getattr(variant, mismatch).sources
        changed = TemporalMean((*sources[:-1], replace(sources[-1], metadata_digest="other")))
        variant = replace(variant, **{mismatch: changed})
    write(f"262x16{name}-g{round(100 * strength)}", variant.metadata(), contrast=True)
    return Panel(corpus, rows[0]["dataset_hash"])


def test_books_use_only_three_caps_and_validate_every_signed_weight(tmp_path):
    panels = {"b262": _panel(tmp_path, "b262", "d768", 64, 0.5)}
    result = compare(tmp_path, panels, "d768", 64, 0.5)
    assert result.levels["book"]["mean_full"]["full"].value == pytest.approx(0.6)
    delta = result.outcomes["book"]["contrast_minus_parent"]
    assert set(delta) == {"4k", "64k", "full", "G4", "G64"}
    assert delta["full"].value == pytest.approx(-0.0012)
    assert result.joint["book"]["contrast_minus_mean_full"].pass_fraction == 1

    path = tmp_path / "cg169-b262-d768-262x16contrast-u64-g50-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["cut_weights"][0] = 0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="contrast metadata"):
        compare(tmp_path, panels, "d768", 64, 0.5)


@pytest.mark.parametrize(
    ("tags", "size", "target", "matched", "strength"),
    [
        (("crossbooks262", "project262"), "d1024", 64, (21, 42, 85, 170), 1.25),
        (("newbooks262", "fresh262"), "d1536", 128, (41, 82, 164, 327), 2.0),
        (("crossbooks262", "project262"), "d2048", 128, (38, 76, 153, 305), 1.5),
    ],
)
def test_joint_pass_uses_paired_draws_and_16k_guard_at_equal_source_weight(
    tmp_path, tags, size, target, matched, strength
):
    panels = {tag: _panel(tmp_path, tag, size, target, strength, matched=matched) for tag in tags}
    result = compare(tmp_path, panels, size, target, strength, matched=True)
    assert result.matched_mean_window == matched
    for source, scale in (("book", 1), ("code", 3), ("book_code", 2)):
        delta = result.outcomes[source]["contrast_minus_mean_full"]
        assert (delta["16k"].low, delta["16k"].value, delta["16k"].high) == pytest.approx((0.00014, 0.00029, 0.00074))
        assert (delta["full"].value, delta["G4"].low, delta["G64"].high) == pytest.approx(
            (-0.001 * scale, 0.001 * scale + 0.0001, 0.001 * scale - 0.0002)
        )
        joint = result.joint[source]["contrast_minus_mean_full"]
        assert joint.passed
        # Failure requires both sampled documents to be "a" in one source and
        # at least one "a" in the other. Source draws are independent.
        assert joint.pass_fraction == pytest.approx(11 / 16 if source == "book_code" else 3 / 4, abs=0.03)
        assert not result.joint[source]["contrast_minus_mean_matched"].passed


@pytest.mark.parametrize("arm", ["full", "cut"])
def test_self_consistent_contrast_must_use_the_same_manifests_as_the_means(tmp_path, arm):
    panels = {"b262": _panel(tmp_path, "b262", "d768", 64, 1.5, mismatch=arm)}
    with pytest.raises(ValueError, match=f"scored {arm} mean"):
        compare(tmp_path, panels, "d768", 64, 1.5)


def test_individually_valid_source_files_must_share_one_model(tmp_path):
    panels = {tag: _panel(tmp_path, tag, "d1536", 64, 1.5, digest=tag) for tag in ("crossbooks262", "project262")}
    with pytest.raises(ValueError, match="across sources"):
        compare(tmp_path, panels, "d1536", 64, 1.5)


def test_larger_gain_from_worse_64k_alone_fails_and_inputs_must_match(tmp_path):
    panels = {"b262": _panel(tmp_path, "b262", "d768", 64, 1.5)}
    path = tmp_path / "cg169-b262-d768-262x16contrast-u64-g150-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        baseline = 0.9 if row["uid"] == "a" else 0.5
        row["bits"] = (baseline + (0.0004 if row["condition"] == "64k" else 0)) * row["n_bytes"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = compare(tmp_path, panels, "d768", 64, 1.5)
    name = "contrast_minus_mean_full"
    assert result.outcomes["book"][name]["G64"].low == pytest.approx(0.0004)
    assert not result.joint["book"][name].passed
    assert result.joint["book"][name].pass_fraction == 0

    rows[0]["prompt_hash"] = "different history"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, "d768", 64, 1.5)


@pytest.mark.parametrize(("anchor", "strength"), [("cut", 1.0), ("matched", 0.5)])
def test_transfer_uses_only_its_own_donors_and_same_paired_guards(tmp_path, anchor, strength):
    panels = {
        tag: _panel(tmp_path, tag, "d768", 64, strength, anchor=anchor, matched=(21, 42, 83, 166))
        for tag in ("crossbooks262", "project262")
    }
    result = compare(tmp_path, panels, "d768", 64, strength, matched=True, anchor=anchor)
    name = f"transfer_{anchor}_minus_"
    effects = result.outcomes["book_code"]
    assert effects[name + "mean_full"]["full"].value == pytest.approx(-0.002)
    assert effects[name + "parent"]["G64"].low == pytest.approx(0.0018)
    assert effects[name + "mean_matched"]["full"].high == pytest.approx(-0.0017)
    assert result.joint["book_code"][name + "mean_full"].passed
    assert not result.joint["book_code"][name + "mean_matched"].passed


@pytest.mark.parametrize("arm", ["full", "cut", "matched"])
def test_transfer_rejects_self_consistent_substitution_of_any_donor(tmp_path, arm):
    panel = _panel(tmp_path, "b262", "d1536", 128, 0.75, anchor="cut", matched=(41, 82, 164, 327), mismatch=arm)
    with pytest.raises(ValueError, match=f"scored {arm} mean"):
        compare(tmp_path, {"b262": panel}, "d1536", 128, 0.75, matched=True, anchor="cut")


def test_valid_transfer_scores_cannot_be_relabeled_as_another_anchor_or_strength(tmp_path):
    panel = _panel(tmp_path, "b262", "d1024", 64, 0.25, anchor="cut", matched=(21, 42, 85, 170))
    path = tmp_path / "cg169-b262-d1024-262x16transfer-u64-cut-g25-a.jsonl"
    for anchor, strength in (("matched", 0.25), ("cut", 1.5)):
        target = tmp_path / f"cg169-b262-d1024-262x16transfer-u64-{anchor}-g{round(100 * strength)}-a.jsonl"
        target.write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match="strength or anchor"):
            compare(tmp_path, {"b262": panel}, "d1024", 64, strength, matched=True, anchor=anchor)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["matched_weights"][0] = 0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="transfer metadata"):
        compare(tmp_path, {"b262": panel}, "d1024", 64, 0.25, matched=True, anchor="cut")
