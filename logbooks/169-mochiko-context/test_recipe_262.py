# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from . import contraction
from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .matched_exposure import CONTINUATION, DEFAULT
from .pool_audit import overlap_digest
from .recipe_262 import fit
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel

SAVES = (8, 16, 32, 64, 128, 256, 512, 1024, 1833)


def _archive(root, group, origin, target, *, mean=False):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        raw, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(s) for s in raw.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        templates[tag] = rows
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])

    def save(branch="ih", t=target, *, shock=0.0, replacement=None, offset=2.0):
        end = SAVES.index(t) + 1
        sources = []
        for u in SAVES[end - (4 if mean else 1) : end]:
            if branch == "dir":
                run = PILOTS["d2048"] if u <= 128 else DIRECT_END
            else:
                run = STAGED_END if u > 128 else CONTINUATION if u > 32 else DEFAULT
            digest = "changed" if u == replacement else str(u)
            sources.append(Endpoint(_checkpoint("grug/" + run, 224884 + u), digest, "master_params"))
        metadata = TemporalMean(tuple(sources)).metadata() if mean else {"checkpoint": sources[0].path}
        label = branch + ("mean" if mean else "")
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-d2048-262x16{label}-u{t}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if branch == "ih" else rows:
                    weight = (1 if row["uid"] == "a" else 3) * (1 if row["source"] == "book" else 2)
                    slope = {"4k": -2, "16k": 1, "64k": 2, "full": -1}.get(row["condition"], 10)
                    x = math.log2(t / origin) + (offset if branch == "ih" else 0)
                    loss = 0.7 + 0.0001 * weight * slope * x
                    if row["condition"] == "full":
                        loss += shock
                    record = dict(
                        row,
                        size="d2048",
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=loss * row["n_bytes"],
                        conditional={"delta_bits": {"unused": 2}},
                        **metadata,
                    )
                    stream.write(json.dumps(record) + "\n")

    save("dir", origin)
    save("dir", target)
    save("ih", origin)
    if not mean or origin >= 256:
        save("ih", origin // 4)
        save("ih", origin // 2)
    return panels, save


@pytest.mark.parametrize(
    ("group", "mean", "origin", "target"),
    [
        ("cross", False, 128, 256),
        ("cross", False, 512, 1833),
        ("fresh", True, 128, 1024),
        ("cross", True, 256, 512),
        ("fresh", True, 512, 1024),
        ("cross", True, 1024, 1833),
    ],
)
def test_transfer_is_sealed_and_paired_across_recipes(tmp_path, group, mean, origin, target):
    panels, save = _archive(tmp_path, group, origin, target, mean=mean)
    frozen = fit(tmp_path, panels, origin, target, mean=mean)
    assert not frozen.verification
    save(shock=0.0004)
    result = fit(tmp_path, panels, origin, target, mean=mean, verify=True)
    assert result.forecast == frozen.forecast
    json.dumps(asdict(result), allow_nan=False)
    for source, scale in (("book", 1), ("code", 2), ("book_code", 1.5)):
        # Byte weighting gives 2.5 within each source, then equal domain weights.
        gain = 3 * 0.0001 * 2.5 * scale
        steps = math.log2(target / origin)
        forecasts = result.forecast[source]
        assert forecasts["hold"]["G64"].value == pytest.approx(gain * 2)
        assert forecasts["copy"]["G64"].value == pytest.approx(gain * steps)
        assert forecasts["half_offset"]["G64"].value == pytest.approx(gain * (steps + 1))
        assert forecasts["transfer"]["G64"].value == pytest.approx(gain * (steps + 2))
        if mean and origin == 128:
            assert "log" not in forecasts and "inverse_root" not in forecasts
        else:
            assert forecasts["log"]["G64"].value == pytest.approx(gain * (steps + 2))
            assert forecasts["inverse_root"]["G64"].value < forecasts["log"]["G64"].value
        test = result.verification[source].methods["transfer"]
        assert test.error["full"].value == pytest.approx(-0.0004)
        assert test.error["G64"].value == pytest.approx(0.0004)
        # Only the endpoint shock survives on every paired bootstrap draw.
        assert test.max_error.high == pytest.approx(0.0004, abs=1e-14)
        assert test.max_error.low == pytest.approx(0.0004, abs=1e-14)


@pytest.mark.parametrize("mean", [False, True])
def test_staged_target_rejects_direct_alias_at_same_absolute_step(tmp_path, mean):
    panels, _ = _archive(tmp_path, "cross", 256, 512, mean=mean)
    suffix = "mean" if mean else ""
    path = tmp_path / f"cg169-project262-d2048-262x16ih{suffix}-u512-a.jsonl"
    for tag in GROUPS["cross"]:
        alias = path.with_name(path.name.replace("project262", tag))
        alias.write_bytes(alias.with_name(alias.name.replace("16ih", "16dir")).read_bytes())
    assert "transfer" in fit(tmp_path, panels, 256, 512, mean=mean).forecast["code"]
    with pytest.raises(ValueError, match=r"four-save window|checkpoint"):
        fit(tmp_path, panels, 256, 512, mean=mean, verify=True)


def test_mean_rejects_changed_staged_prefix_across_windows(tmp_path):
    panels, save = _archive(tmp_path, "fresh", 256, 1833, mean=True)
    save("ih", 128, replacement=32)
    with pytest.raises(ValueError, match="overlapping means"):
        fit(tmp_path, panels, 256, 1833, mean=True)


def test_overlap_is_paired_and_exclusion_follows_validation(tmp_path):
    panels, save = _archive(tmp_path, "cross", 128, 512)
    skip = overlap_digest(panels["project262"].sha256, "a")
    frozen = fit(tmp_path, panels, 128, 512, exclude_overlap=skip)
    assert frozen.documents == {"book": 2, "code": 1}
    assert frozen.forecast["code"]["transfer"]["G64"].value == pytest.approx(0.0072)
    save()
    path = tmp_path / "cg169-project262-d2048-262x16ih-u512-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["prompt_hash"] = "wrong"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        fit(tmp_path, panels, 128, 512, exclude_overlap=skip, verify=True)


def test_contraction_forecasts_diminishing_handoff_difference_without_the_staged_target(tmp_path):
    panels, save = _archive(tmp_path, "fresh", 512, 1024, mean=True)
    for step, offset in ((128, 2.0), (256, 1.0), (512, 0.5)):
        save("dir", step)
        save("ih", step, offset=offset)
    frozen = contraction.fit(tmp_path, panels, 512, 1024)
    assert frozen.retention.value == pytest.approx(0.5)
    assert frozen.forecast["book_code"]["fitted"]["G64"].value == pytest.approx(0.00140625)
    save("ih", 1024, offset=0.25)
    result = contraction.fit(tmp_path, panels, 512, 1024, verify=True)
    assert frozen.forecast == result.forecast
    assert result.verification["code"].methods["fitted"].max_error.high < 2e-15
    assert result.minus_transfer["book_code"]["fitted"].value == pytest.approx(-0.00028125)
    json.dumps(asdict(result), allow_nan=False)


def test_retention_pools_sources_and_fits_each_resample_without_counting_gain_twice():
    # In the first draw one domain halves an initial 2-unit short loss.
    # The other holds a 1-unit full loss. The remaining draws reverse or grow.
    x = np.zeros((3, 2, 4, 5))
    x[:, 0, 0, 0] = [2, 1, 0.5]
    x[:, 1, 0, 3:] = [1, -1]
    x[:, 0, 1, 0] = [1, -1, 1]
    x[:, 1, 2, 0] = [1, 2, 3]
    np.testing.assert_allclose(contraction.retention(x), [4.5 / 7, 0, 1, 0], rtol=1e-14, atol=0)
