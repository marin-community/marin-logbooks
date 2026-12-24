# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict
from statistics import mean

import pytest

from .adjacent import adjacent_examples
from .chunk_boundary import ADAPTIVE_PILOTS, HALF_CUT_PILOTS, LONG_CUT_PILOTS, TERMINAL_CUT_PILOTS
from .corpus import Example
from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .exposure_clock import ShortDrift, fit
from .interpolate import Endpoint
from .long_agents import write_panel
from .long_books import HISTORY_GRID
from .matched_exposure import CONTINUATION, DEFAULT
from .pool_audit import overlap_digest
from .prefix_swap import _hash
from .progress_recipes import PILOTS as PROGRESS
from .progress_recipes import WINDOWS
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

LAST = {
    "d768": (16, 32, 64, 95),
    "d1024": (32, 64, 128, 254),
    "d1536": (128, 256, 512, 754),
    "d2048": (256, 512, 1024, 1833),
}
PILOT = (32, 64, 128, 256)
HALF = 2 * 65536 * 65537 / (196608 * 196609)


def _doublings(early, late, period=None, kept=0.0):
    clock = (u - math.ceil(u / period) * (1 - kept) if period else u for u in late)
    return mean(map(math.log2, clock)) - mean(map(math.log2, early))


def _archive(root, size="d2048", pilot=False, *, adjacent=False):
    panels, templates = {}, {}
    for tag in GROUPS["cross"] + GROUPS["fresh"]:
        folder = root / tag
        folder.mkdir()
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "a"
        caps = {k: [1] for k in HISTORY_GRID}
        raw, corpus = ordinary_panel(folder, [(source, tag + "a", unit, caps), (source, tag + "b", unit * 3, caps)])
        templates[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])
        if adjacent and tag in GROUPS["fresh"]:
            docs = [
                Example(
                    source, tag + uid, {cap: "!" * i + unit * 4 * n for i, cap in enumerate(HISTORY_GRID)}, "held out"
                )
                for uid, n in (("a", 1), ("b", 3))
            ]
            original = folder / "original.gz"
            panels[tag] = Panel(original, write_panel(original, docs))
            digest, moved = adjacent_examples(docs)
            index = {e.uid: e for e in moved}
            templates[tag] = [r for r in templates[tag] if r["condition"] in ("4k", "16k", "64k", "full")]
            for row in templates[tag]:
                ex = index[row["uid"]]
                row.update(
                    n_bytes=len(ex.target.encode()),
                    dataset_hash=digest,
                    target_hash=_hash(ex.target),
                    prompt_hash=_hash(ex.prompts[row["condition"]]),
                )

    def save(d, window, label, run, *, period=None, kept=0, shock=0.0, replace=None):
        parent, origin = DIRECT_65K[d]
        stem = "65dir"
        metadata = {"checkpoint": _checkpoint(parent, origin)}
        if window:
            endpoints = []
            for t in window:
                owner = run
                if d == "d2048" and label == "dir" and t > 128:
                    owner = DIRECT_END
                if label == "ih" and t <= 128:
                    owner = DEFAULT if t <= 32 else CONTINUATION
                path = _checkpoint("grug/" + owner, origin + t)
                endpoints.append(Endpoint(path, "changed" if t == replace else str(t), "master_params"))
            metadata = TemporalMean(tuple(endpoints)).metadata()
            stem = f"262x16{label}mean-u{window[-1]}"
        x = _doublings(WINDOWS[d], window or WINDOWS[d])
        z = _doublings(WINDOWS[d], window or WINDOWS[d], period, kept)
        for tag in GROUPS["fresh" if d == size else "cross"]:
            marker = "adj" if adjacent and d == size else ""
            path = root / f"cg169-{marker}{tag}-{d}-{stem}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(templates[tag]) if x else templates[tag]:
                    first = row["uid"].endswith("a")
                    slope = 0.0002 if first else 0.0004
                    if row["source"] == "code":
                        # A single known overlap would strongly distort both paired fits.
                        slope = 0.05 if tag == "project262" and first else 0.0006
                    base = 0.9 - 0.1 * list(LAST).index(d) + 0.001 * (label == "ih")
                    loss = base * (1 - 0.0007 * x)
                    if row["condition"] == "full":
                        loss -= 0.016 - 0.0008 * (label == "ih") + slope * z
                        loss += shock
                    entry = dict(
                        row,
                        **metadata,
                        size=d,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=row["n_bytes"] * loss,
                    )
                    del entry["token_bits"]
                    stream.write(json.dumps(entry) + "\n")

    for d in LAST:
        if d == size:
            break
        save(d, WINDOWS[d], "progressordinary", PROGRESS[d, "ordinary"])
        save(d, LAST[d], "dir", PILOTS[d])
        if pilot:
            for t in {"d768": (8, 16), "d1024": (32, 64), "d1536": (64, 128)}[d]:
                save(d, (t // 8, t // 4, t // 2, t), "dir", PILOTS[d])
    save(size, (), "parent", "")
    staged = size == "d2048" and not pilot
    target = PILOT if pilot else LAST[size]
    if size == "d2048":
        save(size, WINDOWS[size], "dir", PILOTS[size])
    else:
        save(size, WINDOWS[size], "progressordinary", PROGRESS[size, "ordinary"])
    if staged:
        save(size, WINDOWS[size], "ih", STAGED_END)

    def reveal(arm, **kwargs):
        if arm == "direct":
            save(size, target, "dir", PILOTS[size], **kwargs)
        elif arm == "staged":
            save(size, target, "ih", STAGED_END, **kwargs)
        elif arm == "cut4":
            save(size, target, "longthree", LONG_CUT_PILOTS[size], period=4, **kwargs)
        elif arm == "half4" and not staged:
            save(size, target, "halfcut4", HALF_CUT_PILOTS[size], period=4, kept=HALF, **kwargs)
        elif size != "d2048":
            k = int(arm.removeprefix("cut"))
            save(size, target, f"longcut{k}", ADAPTIVE_PILOTS[size, k], period=k, **kwargs)
        else:
            k = 4 if arm == "half4" else int(arm.removeprefix("cut"))
            save(size, target, f"terminalcut{k}", TERMINAL_CUT_PILOTS[k], period=k, kept=HALF if k == 4 else 0, **kwargs)

    def check(*verify, law=ShortDrift.CONSTANT):
        skip = overlap_digest(panels["project262"].sha256, "project262a")
        return fit(
            root,
            panels,
            size,
            pilot=pilot,
            short_drift=law,
            adjacent_target=adjacent,
            verify=verify,
            excluded_project=skip,
        )

    return check, reveal


def test_terminal_width_and_recipe_effect_are_sealed_independently(tmp_path):
    check, reveal = _archive(tmp_path)
    frozen = check()
    assert not frozen.verification
    assert frozen.documents == {"crossbooks262": 2, "project262": 1, "newbooks262": 2, "fresh262": 2}
    assert frozen.slopes["book"]["G64"].value == pytest.approx(0.00035)
    assert frozen.slopes["code"]["G64"].value == pytest.approx(0.0006)
    x = _doublings(WINDOWS["d2048"], LAST["d2048"])
    z = _doublings(WINDOWS["d2048"], LAST["d2048"], 7)
    projected = frozen.forecast["cut7"].primary
    assert projected.levels["book_code"]["full"].value == pytest.approx(0.6 * (1 - 0.0007 * x) - 0.016 - 0.000475 * z)
    assert projected.minus_terminal["code"]["G64"].value == pytest.approx(0.0006 * (z - x))
    assert projected.minus_terminal["book"]["64k"].value == 0
    reveal("direct")
    reveal("staged")
    reveal("cut7")
    result = check("cut7", "staged")
    assert result.forecast == frozen.forecast
    assert result.slopes == frozen.slopes
    assert set(result.verification) == {"direct", "cut7", "staged"}
    json.dumps(asdict(result), allow_nan=False)
    # Distinct resampling seeds avoid cancellation on disjoint panels with identical byte ratios.
    error = result.verification["direct"].levels["book"].methods["primary"].error["G64"]
    assert error.value == pytest.approx(0, abs=1e-14)
    assert error.low < -0.0002 and error.high > 0.0002
    # The within-panel staged effect cancels the document difficulty on every paired draw.
    staged = result.verification["staged"]
    net = staged.effect["book_code"]
    assert net.actual["G64"].value == pytest.approx(-0.0008)
    assert net.methods["primary"].max_error.high < 1e-14
    assert net.methods["hold"].max_error.low > 0.0008
    assert staged.passed["both_sources"].passed
    assert not staged.observed.noninferior["both_sources"].passed


@pytest.mark.parametrize(("size", "pilot"), [("d1024", False), ("d1536", False), ("d2048", True)])
def test_replay_and_pilot_use_two_distinct_fourth_batch_clocks(tmp_path, size, pilot):
    check, reveal = _archive(tmp_path, size, pilot)
    frozen = check()
    window = PILOT if pilot else LAST[size]
    for arm in ("direct", "cut4", "half4"):
        reveal(arm)
    adaptive = {"d1024": ("cut7",), "d1536": ("cut9",)}.get(size, ())
    for label in adaptive:
        reveal(label)
    verified = check("cut4", "half4", *adaptive)
    for label in adaptive:
        # Book slopes differ by .0002 and the two panels are resampled independently.
        # Opposite extreme draws have positive mass above .025, including the half weight for books.
        k = int(label.removeprefix("cut"))
        lost = _doublings(WINDOWS[size], window) - _doublings(WINDOWS[size], window, k)
        error = verified.verification[label].effect["book_code"].methods["primary"].max_error
        assert error.value < 1e-14
        assert error.high == pytest.approx(0.0001 * lost, rel=0, abs=1e-14)
        assert verified.verification[label].effect["code"].methods["primary"].max_error.high < 1e-14
    assert verified.forecast == frozen.forecast
    assert frozen.forecast["cut4"].clock.effective_updates == tuple(u - math.ceil(u / 4) for u in window)
    for arm, kept in (("half4", HALF), ("cut4", 0)):
        clock = frozen.forecast[arm].clock
        assert clock.gain_doublings == pytest.approx(_doublings(WINDOWS[size], window, 4, kept))
        assert verified.verification[arm].effect["code"].methods["primary"].max_error.high < 1e-14
    if pilot:
        assert frozen.forecast["direct"].clock.short_doublings == pytest.approx(1)
        # Each interpolated mean has saves t/8, t/4, t/2, t. Its mean log step is log2(t) - 1.5.
        doublings = mean(
            math.log2(LAST[d][-1] * 256 / 1833) - 1.5 - mean(map(math.log2, WINDOWS[d]))
            for d in ("d768", "d1024", "d1536")
        )
        assert frozen.forecast["direct"].fraction["book"]["G64"].value == pytest.approx(0.016 + 0.00035 * doublings)


def test_accurate_level_can_lose_to_zero_effect(tmp_path):
    check, reveal = _archive(tmp_path)
    reveal("direct")
    reveal("half4", shock=-0.0003)
    result = check("half4").verification["half4"]
    assert result.levels["code"].methods["primary"].max_error.value == pytest.approx(0.0003)
    assert not result.passed["code"].passed
    assert result.effect["code"].methods["primary"].minus_hold.value > 0


def test_pilot_manifest_is_bound_to_early_saves(tmp_path):
    check, reveal = _archive(tmp_path, pilot=True)
    reveal("direct", replace=128)
    assert not check().verification
    with pytest.raises(ValueError, match="Changed checkpoint"):
        check("direct")
    with pytest.raises(ValueError, match="verification arms"):
        check("cut7")


def test_budget_scaled_short_drift_changes_full_without_moving_gain(tmp_path):
    check, reveal = _archive(tmp_path)
    reveal("direct")
    fixed = check("direct")
    scaled = check("direct", law=ShortDrift.INVERSE_ROOT)
    held = check("direct", law=ShortDrift.ZERO)
    u, v, w = [out.forecast["direct"].primary.levels["code"] for out in (fixed, scaled, held)]
    assert w["64k"].value == pytest.approx(0.6)
    assert w["full"].value > v["full"].value > u["full"].value
    ratio = (w["full"].value - v["full"].value) / (w["full"].value - u["full"].value)
    assert ratio == pytest.approx(mean(math.sqrt(t / 1833) for t in (95, 254, 754)))
    assert u["G64"] == v["G64"] == w["G64"]


def test_adjacent_recipient_predicts_from_original_donors_and_checks_earlier_targets(tmp_path):
    check, reveal = _archive(tmp_path, adjacent=True)
    frozen = check(law=ShortDrift.INVERSE_ROOT)
    reveal("direct", shock=0.001)
    verified = check("direct", law=ShortDrift.INVERSE_ROOT)
    assert frozen.forecast == verified.forecast
    assert verified.verification["direct"].levels["book_code"].methods["primary"].error["G64"].value == pytest.approx(
        0.001
    )
    path = tmp_path / "cg169-adjfresh262-d2048-65dir-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == rows[0]["uid"]:
            row["target_hash"] = _hash("held out")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Prompt, target or document"):
        check()
