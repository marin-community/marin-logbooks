# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import numpy as np
import pytest

from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .matched_exposure import CONTINUATION, DEFAULT
from .mean_width import Anchor, fit
from .pool_audit import overlap_digest
from .progress_recipes import PILOTS as PROGRESS_PILOTS
from .progress_recipes import WINDOWS as EARLY
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

WINDOWS = {
    "d768": (16, 32, 64, 95),
    "d1024": (32, 64, 128, 254),
    "d1536": (128, 256, 512, 754),
    "d2048": (256, 512, 1024, 1833),
}


def _archive(root, group, recipient, anchor=Anchor.PARENT):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        folder = root / tag
        folder.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        raw, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        templates[tag] = [json.loads(s) for s in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(size, mean, last_run=None):
        parent, start = DIRECT_65K[size]
        index = list(WINDOWS).index(size) + 1
        staged = size == "d2048" and anchor == Anchor.STAGED
        stem = "65dir"
        identity = {"checkpoint": _checkpoint(parent, start)}
        if mean or anchor != Anchor.PARENT:
            steps = WINDOWS[size] if mean else EARLY[size]
            branch = "ih" if staged else "dir"
            if mean:
                pilot = (last_run or (STAGED_END if staged else DIRECT_END)) if size == "d2048" else PILOTS[size]
                runs = [pilot] * 4
            elif staged:
                runs = [DEFAULT, DEFAULT, CONTINUATION, CONTINUATION]
            elif size == "d2048":
                runs = [PILOTS[size]] * 4
            else:
                runs = [PROGRESS_PILOTS[size, "ordinary"]] * 4
                branch = "progressordinary"
            stem = f"262x16{branch}mean-u{steps[-1]}"
            paths = [_checkpoint(f"grug/{run}", start + u) for run, u in zip(runs, steps, strict=True)]
            identity = TemporalMean(
                tuple(Endpoint(p, f"hash-{u}", "master_params") for u, p in enumerate(paths))
            ).metadata()
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-{size}-{stem}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if mean else rows:
                    cap = row["condition"]
                    code = row["source"] == "code"
                    loss = 1.0 - 0.04 * index - (0.01 if cap == "full" else 0)
                    if cap == "full" and anchor != Anchor.PARENT:
                        if not mean:
                            loss -= 0.0001 * index
                        if staged:
                            loss -= 0.0007 if mean else 0.0003
                    if mean:
                        # The held change is the average donor change plus a
                        # constant full-loss shock and a code-only short shock.
                        weight = index / 2 if size == recipient else index
                        change = 0.0001 * weight * (1 if row["uid"] == "a" else 3) * (2 if code else 1)
                        loss += {"4k": 0.0002, "16k": 0.00042, "64k": 0.2 * change, "full": -change}.get(cap, 0)
                        if size == recipient:
                            loss += {"16k": 0.0001 * code, "full": 0.000075}.get(cap, 0)
                    entry = dict(
                        row,
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * row["n_bytes"],
                        **identity,
                    )
                    del entry["token_bits"]
                    stream.write(json.dumps(entry) + "\n")

    for size in WINDOWS:
        save(size, False)
        if size == recipient:
            break
        save(size, True)
    return panels, save


@pytest.mark.parametrize("group,size", [("cross", "d2048"), ("fresh", "d1536"), ("cross", "d1024")])
def test_terminal_only_forecast_pairs_width_changes_before_verifying_recipient(tmp_path, group, size):
    panels, save = _archive(tmp_path, group, size)
    frozen = fit(tmp_path, panels, size)
    assert frozen.actual is None and not frozen.errors
    assert set(frozen.checkpoints[size]) == {"parent"}
    n = list(WINDOWS).index(size)
    donor_widths = [768, 1024, 1536][:n]
    assert list(frozen.donor_changes) == [f"d{d}" for d in donor_widths]
    # Both panels pool bytes 1:3 within source, and projects carry twice
    # the target bytes but no more weight than books in book_code.
    for source, factor in (("book", 1), ("code", 2), ("book_code", 1.5)):
        unit = 0.00025 * factor
        hold = 1.0 - 0.04 * (n + 1) - 0.01
        primary = frozen.forecast["primary"]
        assert primary.levels[source]["full"].value == pytest.approx(hold - unit * (n + 1) / 2)
        assert primary.change[source]["G64"].value == pytest.approx(1.2 * unit * (n + 1) / 2)
        assert frozen.forecast["nearest"].levels[source]["full"].value == pytest.approx(hold - unit * n)
        if n > 1:
            line = np.polyfit(np.log(donor_widths), -unit * np.arange(1, n + 1), 1)
            trend = np.polyval(line, np.log(int(size[1:])))
            assert frozen.forecast["log_width"].change[source]["full"].value == pytest.approx(trend)
        else:
            assert "log_width" not in frozen.forecast
    save(size, True)
    checked = fit(tmp_path, panels, size, verify=True)
    json.dumps(asdict(checked), allow_nan=False)
    assert frozen.forecast == checked.forecast
    assert checked.forecast["primary"].joint["both_sources"].passed
    assert checked.actual is not None and checked.actual.joint["book_code"].passed
    assert not checked.actual.joint["both_sources"].passed
    assert checked.actual.joint["both_sources"].minimum_margin.value == pytest.approx(-0.00002)
    # The same paired draws cancel the document-dependent effect exactly.
    for source, worst in (("book", 0.000075), ("code", 0.0001), ("book_code", 0.000075)):
        error = checked.errors[source]["primary"]
        assert error.error["full"].value == pytest.approx(-0.000075)
        assert error.error["G64"].value == pytest.approx(0.000075)
        assert (error.max_error.low, error.max_error.high) == pytest.approx((worst, worst), abs=1e-14)
        assert error.minus_hold.value < 0


def test_relative_fraction_and_level_reconstruction_precede_source_average(tmp_path):
    panels, _ = _archive(tmp_path, "fresh", "d2048")
    result = fit(tmp_path, panels)
    report = result.forecast["relative"]
    expected_full = []
    for source, factor in (("book", 1), ("code", 2)):
        start = np.array([0.96, 0.92, 0.88])
        benefit = 0.00025 * np.arange(1, 4) * factor
        short = 0.84 * (1 + np.mean(0.2 * benefit / start))
        ratio = 0.01 / 0.84 + np.mean((0.01 + 1.2 * benefit) / (start + 0.2 * benefit) - 0.01 / start)
        expected_full.append(short * (1 - ratio))
        assert report.levels[source]["64k"].value == pytest.approx(short, abs=1e-14)
        assert report.levels[source]["full"].value == pytest.approx(expected_full[-1], abs=1e-14)
    assert report.levels["book_code"]["full"].value == pytest.approx(np.mean(expected_full), abs=1e-14)


@pytest.mark.parametrize(
    "group,size,anchor",
    [
        ("cross", "d1024", Anchor.PROGRESS),
        ("fresh", "d1536", Anchor.PROGRESS),
        ("cross", "d2048", Anchor.PROGRESS),
        ("fresh", "d2048", Anchor.STAGED),
    ],
)
def test_early_mean_changes_transfer_to_matching_recipient_branch(tmp_path, group, size, anchor):
    panels, save = _archive(tmp_path, group, size, anchor)
    frozen = fit(tmp_path, panels, size, anchor=anchor)
    assert set(frozen.checkpoints[size]) == {anchor}
    assert all(set(frozen.checkpoints[d]) == {"progress", "mean"} for d in frozen.donor_changes)
    index = list(WINDOWS).index(size) + 1
    # Average donor index is half the recipient index. Each early mean
    # already gained .0001 per index, with a further shift on staged D2048.
    base = 0.99 - 0.0401 * index - 0.0003 * (anchor == Anchor.STAGED)
    delta = -(0.000375 - 0.0001) * index / 2
    primary = frozen.forecast["primary"]
    assert primary.levels["book_code"]["full"].value == pytest.approx(base + delta, abs=1e-14)
    assert primary.change["book_code"]["full"].value == pytest.approx(delta, abs=1e-14)
    save(size, True)
    checked = fit(tmp_path, panels, size, anchor=anchor, verify=True)
    assert frozen.forecast == checked.forecast
    error = -0.000075 - 0.0001 * index / 2 + 0.0004 * (anchor == Anchor.STAGED)
    assert checked.errors["book_code"]["primary"].error["full"].value == pytest.approx(error, abs=1e-14)


def test_staged_anchor_rejects_smaller_width_or_direct_endpoint(tmp_path):
    panels, save = _archive(tmp_path, "cross", "d2048", Anchor.STAGED)
    with pytest.raises(ValueError, match="requires d2048"):
        fit(tmp_path, panels, "d1536", anchor=Anchor.STAGED)
    save("d2048", True, DIRECT_END)
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, anchor=Anchor.STAGED, verify=True)


def test_wrong_stage_branch_is_sealed_and_exclusion_follows_token_validation(tmp_path):
    panels, save = _archive(tmp_path, "cross", "d2048")
    skip = overlap_digest(panels["project262"].sha256, "a")
    save("d2048", True, STAGED_END)
    result = fit(tmp_path, panels, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    assert result.forecast["primary"].change["code"]["full"].value == pytest.approx(-0.0012)
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, verify=True, exclude_overlap=skip)
    path = tmp_path / "cg169-project262-d1024-65dir-a.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["n_tokens"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="target token counts"):
        fit(tmp_path, panels, exclude_overlap=skip)
