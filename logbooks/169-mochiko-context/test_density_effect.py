# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from .density_effect import compare
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import DENSITY_PILOTS, TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K


def _delta(row, arm, mean):
    book, cap = row["source"] == "book", row["condition"]
    if arm == "dir":
        return 0
    if arm == "placebo":
        if cap == "full":
            return -0.00065 if book and not mean else -0.0001
        return 0
    return {
        "4k": 0.0001,
        "16k": 0.0001 if book or mean else 0.0007,
        "64k": -0.0002,
        "full": (-0.0013 if row["uid"] == "a" else -0.0009) * (1 if book else 2),
    }.get(cap, 0.1)


def _panel(root, group):
    panels, rows = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {cap: [1] for cap in HISTORY_GRID}
        raw, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        rows[tag] = [json.loads(line) for line in raw.read_text().splitlines()]
        panels[tag] = Panel(corpus, rows[tag][0]["dataset_hash"])

    def save(size, scale=1.0, *, tokens=1):
        start = DIRECT_65K[size][1]
        for arm in ("dir", "placebo", "return"):
            pilot = PILOTS[size] if arm == "dir" else DENSITY_PILOTS[size, arm]
            sources = tuple(
                Endpoint(_checkpoint(f"grug/{pilot}", start + u), pilot, "master_params") for u in (8, 16, 32, 64)
            )
            files = {"": {"checkpoint": sources[-1].path}, "mean": TemporalMean(sources).metadata()}
            for suffix, identity in files.items():
                for tag, examples in rows.items():
                    path = root / f"cg169-{tag}-{size}-262x16{arm}{suffix}-u64-a.jsonl"
                    with path.open("w") as output:
                        for row in reversed(examples) if arm == "return" else examples:
                            baseline = 0.8 if row["uid"] == "a" else 0.4
                            loss = baseline + scale * _delta(row, arm, bool(suffix))
                            record = dict(
                                row,
                                bits=loss * row["n_bytes"],
                                n_tokens=tokens,
                                size=size,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                **identity,
                            )
                            del record["token_bits"]
                            output.write(json.dumps(record) + "\n")

    return panels, save


def test_require_both_comparators_within_each_domain(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d1024")
    result = compare(tmp_path, panels, "d1024", verify=True)
    raw = result.outcomes["book_code"]["raw"]
    # Within domains, documents have weights 1:3. Between domains, use 1:1
    # even though code has twice as many target bytes.
    treatment = raw["return_minus_original"].actual
    placebo = raw["placebo_minus_original"].actual
    assert treatment is not None and placebo is not None
    assert treatment["full"].value == pytest.approx(-0.0015)
    assert treatment["G64"].value == pytest.approx(0.0013)
    assert placebo["full"].value == pytest.approx(-0.000375)
    assert raw["return_minus_original"].joint["actual"].passed
    assert raw["return_minus_placebo"].joint["actual"].passed
    # The pooled mean hides a small improvement over placebo on books and
    # a 16K regression on code. Only the four-save intervention passes.
    book = result.outcomes["book"]["raw"]["return_minus_placebo"]
    assert book.actual is not None
    assert book.actual["full"].value == pytest.approx(-0.00035)
    assert not book.joint["actual"].passed
    assert not result.outcomes["code"]["raw"]["return_minus_original"].joint["actual"].passed
    assert not result.usable["raw"]["actual"].passed
    assert result.usable["mean"]["actual"].pass_fraction == 1


@pytest.mark.parametrize("group", ["cross", "fresh"])
def test_blind_scaled_forecast_pairs_documents_across_widths(tmp_path, group):
    panels, save = _panel(tmp_path, group)
    save("d1024")
    frozen = compare(tmp_path, panels, "d1536")
    scale = (34398 / 268337711) / (33805 / 268332492)
    predicted = frozen.outcomes["book_code"]["raw"]["return_minus_original"]
    assert predicted.actual is None
    assert predicted.prediction["primary"]["full"].value == pytest.approx(-0.0015 * scale)
    assert predicted.prediction["constant"]["full"].value == pytest.approx(-0.0015)
    save("d1536", scale)
    checked = compare(tmp_path, panels, "d1536", verify=True)
    json.dumps(asdict(checked), allow_nan=False)
    verified = checked.outcomes["book_code"]["raw"]["return_minus_original"]
    assert verified.prediction == predicted.prediction
    # Document variation cancels under the correct paired draws. The large
    # effect at the unrelated 32K and 128K views must stay out of max error.
    assert verified.max_absolute_error["primary"].high < 1e-14
    assert verified.max_absolute_error["constant"].value == pytest.approx(0.0015 * (scale - 1))
    assert verified.max_absolute_error["zero"].value == pytest.approx(0.0015 * scale)
    assert checked.usable["raw"]["actual"] == frozen.usable["raw"]["primary"]


def test_exclude_one_project_after_checking_all_targets(tmp_path):
    panels, save = _panel(tmp_path, "cross")
    save("d1024")
    skip = overlap_digest(panels["project262"].sha256, "a")
    result = compare(tmp_path, panels, "d1536", exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    forecast = result.outcomes["book_code"]["mean"]["return_minus_original"]
    assert forecast.prediction["constant"]["full"].value == pytest.approx(-0.0014)
    path = tmp_path / "cg169-project262-d1024-262x16return-u64-a.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for row in records:
        if row["uid"] == "a":
            row["prompt_hash"] = "mismatch"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(tmp_path, panels, "d1536", exclude_overlap=skip)


def test_stronger_64k_loss_improvement_can_erase_the_gain(tmp_path):
    panels, save = _panel(tmp_path, "fresh")
    save("d1024")
    path = tmp_path / "cg169-newbooks262-d1024-262x16returnmean-u64-a.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for row in rows:
        if row["condition"] == "64k":
            row["bits"] -= row["n_bytes"] * 0.0009
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    checked = compare(tmp_path, panels, "d1024", verify=True)
    result = checked.usable["mean"]["actual"]
    # Book 64K improves more than full on average. Only resamples selecting
    # book a twice beat placebo on G64. The other domain always passes.
    assert not result.passed
    assert result.pass_fraction == checked.outcomes["book"]["mean"]["return_minus_placebo"].joint["actual"].pass_fraction
    assert 0 < result.pass_fraction < 1


def test_recipient_checks_tokenization_and_four_save_identity_only_on_verification(tmp_path):
    panels, save = _panel(tmp_path, "fresh")
    save("d1024")
    save("d1536", tokens=2)
    with pytest.raises(ValueError, match="token counts"):
        compare(tmp_path, panels, "d1536", verify=True)
    save("d1536")
    path = tmp_path / "cg169-fresh262-d1536-262x16placebomean-u64-a.jsonl"
    path.write_text(path.read_text().replace(DENSITY_PILOTS["d1536", "placebo"], DENSITY_PILOTS["d1536", "return"]))
    compare(tmp_path, panels, "d1536")
    with pytest.raises(ValueError, match="four-save window"):
        compare(tmp_path, panels, "d1536", verify=True)
