# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .direct_262 import BUDGETS, DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .fourth_width import fit
from .horizon_262 import GRID
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS
from .testing_policy import ordinary_panel
from .train import DIRECT_65K, PUBLISHED_PREFIX


@pytest.fixture
def archive(tmp_path):
    templates, panels = {}, {}
    for tag in GROUPS["cross"]:
        folder = tmp_path / tag
        folder.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {cap: [1] for cap in HISTORY_GRID}
        path, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(size, t, *, shock=0.0):
        run, start = DIRECT_65K[size]
        label = "65dir"
        width = int(size[1:]) / 768
        change = 0.0
        if t:
            run = "grug/" + (DIRECT_END if size == "d2048" and t > 128 else PILOTS[size])
            label = f"262x16dir-u{t}"
            # Changes are linear in log width at equal fractions. Parent levels are curved.
            change = 0.0001 * (8 + math.log(t / BUDGETS[size])) * (1 + math.log(width))
        for tag, rows in templates.items():
            path = tmp_path / f"cg169-{tag}-{size}-{label}-a.jsonl"
            with path.open("w") as out:
                for row in reversed(rows) if t else rows:
                    source = 3 if row["source"] == "code" else 1
                    title = 1 if row["uid"] == "a" else 3
                    cap = row["condition"]
                    factor = {"4k": 1, "16k": 2, "64k": 3, "full": 4}.get(cap, 1)
                    bpb = 0.8 + factor * (0.001 * width**2 - source * title * change)
                    if cap == "16k":
                        bpb += shock
                    item = dict(
                        row,
                        bits=bpb * row["n_bytes"],
                        checkpoint=f"{PUBLISHED_PREFIX}/{run}/2026.12.23/checkpoints/step-{start + t}",
                        size=size,
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1.0,
                    )
                    out.write(json.dumps(item) + "\n")
        return path

    for d in ("d768", "d1024", "d1536"):
        for t in GRID[d]:
            save(d, t)
    return panels, save


def test_predicts_changes_with_non_linear_parents_both_clocks_and_sealed_recipient(tmp_path, archive):
    panels, save = archive
    for d in GRID:
        save(d, 0)
    frozen = {r.target: r for r in fit(tmp_path, panels)}
    assert {r.target for r in frozen.values() if r.primary} == {64, 128, 256, 512, 1024, 1833}
    assert frozen[8].unsupported["fraction_log_width"] == ["d768", "d1024", "d1536"]
    assert "fraction_nearest" not in frozen[8].domains["book"].forecast
    assert frozen[16].unsupported["fraction_log_width"] == ["d768"]
    assert "fraction_log_width" not in frozen[16].domains["code"].forecast
    assert "fraction_mean" in frozen[16].domains["code"].forecast
    assert "step_log_width" in frozen[64].domains["code"].forecast
    assert frozen[128].unsupported["step_log_width"] == ["d768"]
    assert frozen[256].unsupported["step_absolute"] == ["d768", "d1024"]
    assert "step_nearest" not in frozen[1024].domains["code"].forecast
    assert all(d.actual is None and not d.errors for r in frozen.values() for d in r.domains.values())

    save("d2048", 64)
    save("d2048", 1833)
    checked = {r.target: r for r in fit(tmp_path, panels, (64, 1833))}
    assert checked[64].donor_updates["fraction"]["d768"] == pytest.approx(64 * 95 / 1833)
    assert checked[128].domains["book_code"].actual is None
    for t in (64, 1833):
        domain = checked[t].domains["book_code"]
        assert domain.forecast == frozen[t].domains["book_code"].forecast
        # Byte pooling gives a title factor of 2.5. Equal source weighting gives 2.
        expected = 0.0005 * (8 + math.log(t / 1833)) * (1 + math.log(2048 / 768))
        assert domain.primary_change is not None and domain.actual_change is not None
        assert domain.primary_change["G64"].value == pytest.approx(expected)
        assert domain.actual_change["full"].value == pytest.approx(-4 * expected)
        assert domain.primary_change["G64"].low < expected < domain.primary_change["G64"].high
        assert domain.errors["fraction_log_width"].max_error.high < 1e-12
        for method in ("hold", "fraction_nearest", "fraction_mean", "fraction_absolute"):
            assert domain.errors[method].primary_minus_method_max_error.high < 0
            assert domain.errors[method].primary_minus_method_g64_error.high < 0
    assert checked[64].domains["book_code"].errors["step_log_width"].primary_minus_method_max_error.high < 0
    json.dumps(asdict(checked[64]), allow_nan=False)


def test_no_parent_baseline_uses_only_donor_levels_and_three_point_ols(tmp_path, archive):
    panels, save = archive
    # No 65K parents and no D2048 files exist.
    frozen = {r.target: r for r in fit(tmp_path, panels, absolute_only=True)}
    forecasts = frozen[64].domains["book_code"].forecast
    assert set(forecasts) == {"fraction_absolute", "step_absolute"}
    widths = np.array([768, 1024, 1536])
    # Compare with a direct least-squares fit for a nonlinear response.
    base = 0.8 + 0.001 * (widths / 768) ** 2
    coeff = 0.0005 * (1 + np.log(widths / 768))
    for name, fraction in [
        ("fraction_absolute", 64 / 1833),
        ("step_absolute", 64 / np.array([95, 254, 754])),
    ]:
        y = base - coeff * (8 + np.log(fraction))
        predicted = np.polyval(np.polyfit(np.log(widths), y, 1), np.log(2048))
        assert forecasts[name]["4k"].value == pytest.approx(predicted)
    save("d2048", 64)
    result = next(r for r in fit(tmp_path, panels, (64,), absolute_only=True) if r.target == 64)
    domain = result.domains["book_code"]
    assert domain.forecast == forecasts and domain.actual_change is None
    assert domain.errors["fraction_absolute"].max_error.low > 0


def test_paired_middle_donor_perturbation_exclusion_and_rejection_of_wrong_branch(tmp_path, archive):
    panels, save = archive
    for d in GRID:
        save(d, 0)
    save("d1024", 254, shock=0.004)
    path = save("d2048", 1833)
    digest = overlap_digest(panels["project262"].sha256, "b")
    result = next(r for r in fit(tmp_path, panels, (1833,), exclude_overlap=digest) if r.target == 1833)
    domain = result.domains["book_code"]
    expected = np.polyval(np.polyfit(np.log([768, 1024, 1536]), [0, 0.004, 0], 1), np.log(2048))
    error = domain.errors["fraction_log_width"]
    assert error.signed["16k"].value == pytest.approx(expected)
    assert error.max_error.high == pytest.approx(abs(expected))
    # Remove the unscaled mean's intrinsic width error, twice as large at 16K as 4K.
    mean = domain.errors["fraction_mean"].signed
    assert mean["16k"].value - 2 * mean["4k"].value == pytest.approx(0.004 / 3)
    # The matching code project is excluded, while the book with UID b remains.
    assert domain.actual_change is not None
    assert domain.actual_change["G64"].value == pytest.approx(0.0008 * (1 + math.log(2048 / 768)) * (2.5 + 3) / 2)
    path.write_text(path.read_text().replace(DIRECT_END, STAGED_END))
    assert list(fit(tmp_path, panels))
    with pytest.raises(ValueError, match="checkpoint"):
        list(fit(tmp_path, panels, (1833,)))
