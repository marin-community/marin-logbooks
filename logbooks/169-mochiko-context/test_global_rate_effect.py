# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from .direct_262 import PILOTS
from .direct_transfer import Panel
from .global_rate_effect import compare
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import GLOBAL_PILOTS, TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _fixture(root, group):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {k: [1] for k in HISTORY_GRID}
        raw, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        for row in rows:
            del row["token_bits"]
        panels[tag] = Panel(corpus, rows[0]["dataset_hash"])
        templates[tag] = rows

    def save(size, arm="regular", strength=0.0, *, short_cost=0.0):
        start = DIRECT_65K[size][1]
        label = "dir" if arm == "regular" else f"g{arm}"
        pilot = PILOTS[size] if arm == "regular" else GLOBAL_PILOTS[size, arm]
        sources = tuple(
            Endpoint(_checkpoint(f"grug/{pilot}", start + u), pilot, "master_params") for u in (8, 16, 32, 64)
        )
        files = {"": {"checkpoint": sources[-1].path}, "mean": TemporalMean(sources).metadata()}
        for suffix, identity in files.items():
            for tag, examples in templates.items():
                path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}-u64-a.jsonl"
                with path.open("w") as stream:
                    for row in reversed(examples) if arm == "fixed" else examples:
                        first, code = row["uid"] == "a", row["source"] == "code"
                        gap = (0.0024 if first else 0.0008) * (2 if code else 1)
                        delta = {"16k": short_cost if code and first else 0, "full": -strength * gap}
                        loss = (0.9 if first else 0.4) + delta.get(row["condition"], 0) * (1 if suffix else 0.5)
                        record = dict(
                            row,
                            size=size,
                            stage="ctx262k",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                            bits=row["n_bytes"] * loss,
                            **identity,
                        )
                        stream.write(json.dumps(record) + "\n")

    return panels, save


@pytest.mark.parametrize("panel", ["cross", "fresh"])
def test_log_slopes_use_both_arms_and_pair_each_document_across_widths(tmp_path, panel):
    panels, save = _fixture(tmp_path, panel)
    for size in ("d1024", "d1536", "d2048"):
        save(size)
    save("d1024", "scaled", 0.5 * math.log(1.235))
    save("d1024", "fixed", 1.5 * math.log(1.5))
    save("d1536", "scaled", 3.5 * math.log(1.601))
    save("d1536", "fixed", 2.5 * math.log(1.5))
    frozen = compare(tmp_path, panels, "d2048")
    forecast = frozen.outcomes["book_code"]["mean"]["scaled_minus_fixed"]
    assert forecast.actual is None and not forecast.error
    # Document byte weights 1:3 within source give .0012 book, .0024 code.
    # Equal source weights give .0018. Four distinct donor slopes average 2.
    assert forecast.prediction["primary"]["G64"].value == pytest.approx(0.0018 * 2 * math.log(1.962 / 1.5))
    copy = 0.0018 * (0.5 * math.log(1.235) + 3.5 * math.log(1.601) - 4 * math.log(1.5)) / 2
    assert forecast.prediction["copy"]["full"].value == pytest.approx(-copy)

    save("d2048", "scaled", 2 * math.log(1.962))
    save("d2048", "fixed", 2 * math.log(1.5))
    result = compare(tmp_path, panels, "d2048", verify=True)
    json.dumps(asdict(result), allow_nan=False)
    for comparison, verified in result.outcomes["book_code"]["mean"].items():
        assert verified.prediction == frozen.outcomes["book_code"]["mean"][comparison].prediction
        # Independent bootstrap draws for either width or arm would break the cancellation.
        assert verified.max_absolute_error["primary"].high < 1e-14
        assert verified.advantage_over_controls["zero"].low > 0
    raw = result.outcomes["book"]["raw"]["fixed_minus_regular"]
    assert raw.actual is not None and raw.actual["full"].value == pytest.approx(-0.0012 * math.log(1.5))


def test_no_transfer_strict_and_direction_checks_require_both_sources(tmp_path):
    panels, save = _fixture(tmp_path, "fresh")
    save("d2048")
    save("d2048", "scaled", 0.5, short_cost=0.0024)
    save("d2048", "fixed", 0.3)
    result = compare(tmp_path, panels, "d2048", transfer=False, verify=True)
    pooled = result.outcomes["book_code"]["mean"]["scaled_minus_regular"]
    assert pooled.joint["actual"].strict.passed
    # Code requires two copies of b to avoid the 16K cost. Books need at
    # least one copy of a because b alone improves full by only .0004.
    decision = result.both_sources["mean"]["scaled_minus_regular"]["actual"]
    assert not decision.strict.passed
    assert decision.strict.pass_fraction == pytest.approx(0.25 * 0.75, abs=0.025)
    assert decision.direction.pass_fraction == pytest.approx(0.25, abs=0.025)
    fixed = result.both_sources["mean"]["fixed_minus_regular"]["actual"]
    assert fixed.direction.passed and not fixed.strict.passed
    assert not result.both_sources["mean"]["scaled_minus_fixed"]["actual"].direction.passed
    assert result.both_sources["raw"]["scaled_minus_fixed"]["actual"].direction.passed
    assert pooled.max_absolute_error["zero"].value == pytest.approx(0.0009)


def test_exclusion_follows_panel_validation_and_recipient_is_sealed(tmp_path):
    panels, save = _fixture(tmp_path, "cross")
    skip = overlap_digest(panels["project262"].sha256, "a")
    save("d1024")
    save("d1024", "scaled", 1)
    save("d1024", "fixed", 0.5)
    save("d1536")
    save("d1536", "scaled", 2)
    save("d1536", "fixed", 1)
    path = tmp_path / "cg169-project262-d1536-262x16gfixedmean-u64-a.jsonl"
    records = path.read_text()
    path.write_text(records.replace(GLOBAL_PILOTS["d1536", "fixed"], GLOBAL_PILOTS["d1536", "scaled"]))
    frozen = compare(tmp_path, panels, "d1536", exclude_overlap=skip)
    assert frozen.documents == {"book": 2, "code": 1}
    assert frozen.outcomes["code"]["mean"]["scaled_minus_regular"].prediction["copy"]["G64"].value == pytest.approx(
        0.0016
    )
    with pytest.raises(ValueError, match="four-save window"):
        compare(tmp_path, panels, "d1536", exclude_overlap=skip, verify=True)
    rows = [json.loads(s) for s in records.splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["prompt_hash"] = "mismatch"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, "d1536", exclude_overlap=skip, verify=True)
