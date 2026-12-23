# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .normalized_transfer import CHILD, RUNS, fit
from .testing_policy import ordinary_panel

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}
DURATION = {"d768": 3883, "d1024": 10389, "d1536": 30864, "d2048": 75075}


def _fraction(size, t):
    # Independent discrete integral of the linear 5% to 1% schedule, followed
    # by the fractional part of the next step.
    count = int(t)
    total = DURATION[size]
    amount = 0.05 * count - 0.02 * count * (count - 1) / total
    amount += (t - count) * (0.05 - 0.04 * count / total)
    return amount / (0.03 * total + 0.02)


def _gain(size, step):
    scale = {"d768": 0.002, "d1024": 0.003, "d1536": 0.005}
    return scale[size] * max(0.0, math.log2(step / 64))


@pytest.fixture
def panel(tmp_path):
    path, corpus = ordinary_panel(
        tmp_path,
        [(s, str(i), text, {"4k": [1], "full": [1]}) for s in ("book", "code") for i, text in enumerate(("x", "é!"))],
    )
    template = [json.loads(line) for line in path.read_text().splitlines()]

    def save(size, update, change=0.0, *, run=None):
        path = tmp_path / f"cg169-p65-{size}-65x16gd4k-u{update}-a.jsonl"
        name = run or (CHILD if size == "d2048" and update > 2048 else RUNS[size])
        with path.open("w") as out:
            for row in template:
                n = row["n_bytes"]
                short = 1 + 0.02 * (row["source"] == "book") + 0.04 * (n == 3)
                gain = 0.04 + change * (1.3 if n == 1 else 0.9)
                row.update(
                    bits=n * (short if row["condition"] == "4k" else short - gain),
                    size=size,
                    stage="ctx65k",
                    checkpoint=f"root/grug/{name}/2026.12.23/checkpoints/step-{HANDOFF[size] + update}",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                )
                out.write(json.dumps(row) + "\n")
        return path

    def complete(size):
        for update in (8, 32, 64, 128, 256, 384, 512, 768):
            save(size, update, _gain(size, update))

    complete("d768")
    return corpus, save, complete


def test_fraction_projects_kinked_donor_changes_and_remains_sealed_until_verification(tmp_path, panel):
    corpus, save, complete = panel
    complete("d1024")
    for t in (32, 64, 128):
        save("d1536", t)
    for t in (256, 512, 768):
        save("d1536", t).write_text("sealed")
    blind = list(fit(tmp_path, corpus, "d1536", 128))
    # Both mapped starting points are below the kink at 64. Later points
    # interpolate between different adjacent pairs at the two widths.
    a = _gain("d768", 512 * 11420 / 90767)
    b = _gain("d1024", 512 * 30552 / 90767)
    expected = (a + b) / 2
    save("d1536", 512, expected)
    checked = list(fit(tmp_path, corpus, "d1536", 128, verify=(512,)))
    assert all(r.actual is None for r in blind)
    assert [r.forecast for r in blind] == [r.forecast for r in checked]
    assert {r.target for r in checked if r.actual is not None} == {512}
    rows = {r.method: r for r in checked if r.target == 512}
    fraction = rows["fraction"]
    assert fraction.forecast == pytest.approx({"4k": 1.04, "full": 1 - expected, "G4": 0.04 + expected})
    assert rows["fraction_nearest"].forecast["G4"] == pytest.approx(0.04 + b)
    assert rows["raw"].forecast["G4"] == pytest.approx(0.045)
    assert rows["raw_nearest"].forecast["G4"] == pytest.approx(0.046)
    assert fraction.max_absolute_error < 1e-12
    assert fraction.error["G4"].low == pytest.approx(0, abs=1e-12)
    assert fraction.error["G4"].high == pytest.approx(0, abs=1e-12)
    assert fraction.minus_hold_max_error.high < 0
    assert rows["raw"].minus_fraction_max_error.low > 0


@pytest.mark.parametrize("recipient", ["d1024", "d2048"])
def test_integrated_fraction_uses_whole_cooldown_and_never_extrapolates(tmp_path, panel, recipient):
    corpus, save, complete = panel
    if recipient == "d2048":
        complete("d1024")
    for t in (32, 64, 128):
        save(recipient, t)
    predictions = list(fit(tmp_path, corpus, recipient, 128))
    for row in predictions:
        if row.method == "exposure":
            for size, (a, b) in row.donor_updates.items():
                assert 8 <= a < b <= 768
                assert _fraction(size, a) == pytest.approx(_fraction(recipient, 128))
                assert _fraction(size, b) == pytest.approx(_fraction(recipient, row.target))
    if recipient == "d2048":
        # D768's matched origin is 6.62, earlier than the first donor checkpoint.
        by_step = {(r.target, r.method): r for r in predictions}
        assert set(by_step[512, "raw"].donor_updates) == {"d1024"}
        assert set(by_step[512, "raw_all"].donor_updates) == {"d768", "d1024"}
        assert (1024, "raw") not in by_step
        assert by_step[4096, "fraction"].donor_updates["d1024"][1] == pytest.approx(4096 * 30552 / 220788)


def test_optional_donor_drops_at_unsupported_horizons_and_continuation_must_match(tmp_path, panel):
    corpus, save, complete = panel
    complete("d1024")
    complete("d1536")
    for t in (64, 128, 256):
        save("d2048", t, 0.002 * math.log2(t))
    save("d2048", 3072, run=CHILD[:-8] + "1234abcd")
    with pytest.raises(ValueError, match="Unverified continuation"):
        list(fit(tmp_path, corpus, "d2048", 256, verify=(3072,)))
    save("d2048", 3072, 0.002 * math.log2(3072))
    rows = list(fit(tmp_path, corpus, "d2048", 256, include_d1536=True, verify=(3072,)))
    nearest = {r.target: list(r.donor_updates) for r in rows if r.method == "fraction_nearest"}
    assert nearest[1024] == ["d1536"]
    assert nearest[2048] == ["d1024"]
    assert nearest[4096] == ["d1024"]
    assert next(r for r in rows if r.target == 3072 and r.method == "log").max_absolute_error < 1e-12
