# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from . import doubling_262
from .direct_262 import BUDGETS, DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .horizon_262 import GRID
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .rolling_262 import fit
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


@pytest.fixture
def archive(tmp_path):
    panels = {}
    for tag in GROUPS["cross"]:
        source = PANELS[tag][0]
        folder = tmp_path / tag
        folder.mkdir()
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        path, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        for slope, (size, grid) in enumerate(GRID.items(), 1):
            for t in (0, *grid):
                run, start = DIRECT_65K[size]
                label = "65dir"
                age = 0.0
                if t:
                    run = "grug/" + (DIRECT_END if size == "d2048" and t > 128 else PILOTS[size])
                    label = f"262x16dir-u{t}"
                    age = 12 + math.log2(t / BUDGETS[size])
                output = tmp_path / f"cg169-{tag}-{size}-{label}-a.jsonl"
                with output.open("w") as out:
                    for row in reversed(rows) if t else rows:
                        factor = (3 if row["uid"] == "b" else 1) * (3 if source == "code" else 1)
                        loss = 1 + 0.01 * slope - (0.00004 * factor * slope * age if row["condition"] == "full" else 0)
                        bits = loss * row["n_bytes"]
                        item = dict(
                            row,
                            bits=bits,
                            token_bits=[bits],
                            size=size,
                            stage="ctx262k",
                            checkpoint=_checkpoint(run, start + t),
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                        )
                        out.write(json.dumps(item) + "\n")
    return panels


def test_equal_trajectories_separate_the_last_short_interval_and_pair_all_windows(tmp_path, archive):
    result = fit(tmp_path, archive, 256)
    json.dumps(asdict(result), allow_nan=False)
    exact, last = result.summary["doubling"], result.summary["terminal"]
    assert exact.windows == {"d1024": 4, "d1536": 5, "d2048": 3}
    assert last.windows == {"d1024": 1, "d1536": 1}
    # The two titles have 1:3 byte weights. Code has twice the bytes of books,
    # with equal source weight. The three held losses rise by 4, 6 and 8e-4.
    hold = exact.methods["hold"]
    assert hold["full_mae"].value == pytest.approx(0.0006)
    assert hold["g64_mae"].value == pytest.approx(0.0006)
    assert hold["pass_rate"].value == pytest.approx(1 / 3)
    assert hold["mean_worst"].low < hold["mean_worst"].high
    assert exact.methods["log"]["mean_worst"].high < 1e-13
    assert exact.minus_log["hold"]["mean_worst"].value == pytest.approx(0.0006)
    assert exact.minus_hold["log"]["pass_rate"].value == pytest.approx(2 / 3)
    # Common and hold errors coincide in every draw, despite changing by title.
    delta = exact.minus_hold["common"]["mean_worst"]
    assert (delta.low, delta.value, delta.high) == pytest.approx((0, 0, 0), abs=1e-13)
    shorter = 0.0004 * math.log2(254 / 128), 0.0006 * math.log2(754 / 512)
    assert last.methods["hold"]["full_mae"].value == pytest.approx(np.mean(shorter))
    total = ((4 * 0.0004 + shorter[0]) / 5 + (5 * 0.0006 + shorter[1]) / 6 + 0.0008) / 3
    assert result.summary["all"].methods["hold"]["full_mae"].value == pytest.approx(total)


def test_next_save_matches_existing_predictions_and_no_pilot_uses_only_parent_anchor(tmp_path, archive):
    result = fit(tmp_path, archive, 1833)
    top = [r for r in result.windows if r.recipient == "d2048"]
    assert [r.target for r in top] == [64, 128, 256, 512, 1024, 1833]
    assert top[-1].interval == "terminal"
    for row in (top[2], top[-1]):
        target, updates = row.target, row.prefix
        existing = doubling_262.fit(tmp_path, archive, "d2048", updates[-1], (target,))
        assert updates == existing.prefix
        for method, verification in existing.verification["book_code"][target].methods.items():
            expected = {k: v.value for k, v in verification.error.items()}
            assert row.error[method] == pytest.approx(expected, abs=1e-13)
        age = 12 + math.log2(target / 1833)
        assert row.error["parent_fraction"]["full"] == pytest.approx(0.0004 * age)
        assert row.error["fraction"]["G64"] == pytest.approx(-0.0004 * math.log2(target / updates[-1]))
        line = np.polyfit(np.array(updates) ** -0.5, np.log2(updates), 1)
        difference = math.log2(target) - np.polyval(line, target**-0.5)
        assert row.error["inverse_root"]["full"] == pytest.approx(0.0008 * difference)


def test_read_ceiling_and_overlap_removal_preserve_full_validation(tmp_path, archive):
    later = tmp_path / "cg169-project262-d2048-262x16dir-u512-a.jsonl"
    later.write_text(later.read_text().replace(DIRECT_END, STAGED_END))
    skip = overlap_digest(archive["project262"].sha256, "b")
    replay = fit(tmp_path, archive, 256, exclude_overlap=skip)
    assert replay.windows[-1].target == 256
    assert replay.windows[-1].error["hold"]["full"] == pytest.approx(0.00004 * 4 * (2.5 + 3) / 2)
    with pytest.raises(ValueError, match="checkpoint"):
        fit(tmp_path, archive, 512, exclude_overlap=skip)
    held = tmp_path / "cg169-project262-d2048-262x16dir-u256-a.jsonl"
    kept = [line for line in held.read_text().splitlines() if json.loads(line)["uid"] != "b"]
    held.write_text("\n".join(kept))
    with pytest.raises(ValueError, match="Score sets differ"):
        fit(tmp_path, archive, 256, exclude_overlap=skip)
