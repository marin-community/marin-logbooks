# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from math import log2

import pytest

from . import test_budget_scorecard
from .budget_scorecard import ARMS, PARENTS, PILOTS
from .schedule_end import ENDPOINTS, scorecard

panel = test_budget_scorecard.panel


@pytest.fixture
def pilots(panel):
    corpus, save = panel
    children = {parent: child for child, parent in PARENTS.items()}

    def write(size, arm, *, endpoint=False, run=None):
        small = size == "d768"
        end = 534 if small else 1429
        index = ARMS.index(arm) + 1
        slope = index * (0.001 if small else 0.002)

        def gain(t, doc):
            # Only the 128 and last calibration points determine the anchored slope.
            value = 0.2 + slope * log2(t / 128)
            if t != end:
                return value + (0.01 if t < 128 or t == 256 else 0)
            # Opposite domain effects cancel before absolute errors. The document
            # noise has zero byte-weighted mean and cancels for contrasts.
            domain = 0.02 if doc.source == "book" else -0.02
            noise = -0.0003 if doc.uid == "1" else 0.0001
            return value + index * (0.001 if small else -0.003) + domain + noise

        if endpoint:
            save(size, arm, (end,), gain, run=run or ENDPOINTS[size, arm])
            return
        save(size, arm, (8, 32, 64, 128), gain)
        later = (256, 384) if small else (256, 512, 1024)
        save(size, arm, later, gain, run=children.get(PILOTS[size, arm]))

    for size in ("d768", "d1024"):
        for arm in ARMS:
            write(size, arm)
    return corpus, write


def test_opening_d768_adds_only_the_raw_same_recipe_increment_to_d1024(tmp_path, pilots):
    corpus, write = pilots
    for size, t in (("d768", 512), ("d768", 534), ("d1024", 1429)):
        (tmp_path / f"cg169-p65-{size}-65x4-u{t}-a.jsonl").write_text("sealed")
    blind = scorecard(tmp_path, corpus)
    assert not blind.benchmarks and not blind.changes
    assert all(row.actual is None and "transfer" not in row.predictions for row in blind.forecasts)
    for arm in ARMS:
        write("d768", arm, endpoint=True)
    first = scorecard(tmp_path, corpus, verify="d768")
    for old, new in zip(blind.forecasts, first.forecasts, strict=True):
        for method, forecast in old.predictions.items():
            assert forecast == new.predictions[method]
        if new.size == "d768":
            assert new.actual is not None and "transfer" not in new.predictions
        else:
            assert new.actual is None
            n = ARMS.index(new.arm) + (1 if new.quantity == "level" else 0)
            delta = n * 0.001 * (1 + log2(534 / 384))
            values = new.predictions
            assert values["transfer"].value == pytest.approx(values["hold"].value + delta)
            assert values["anchored_log"].value == pytest.approx(values["hold"].value + n * 0.002 * log2(1429 / 1024))


def test_verified_mae_pairs_documents_and_keeps_transfer_on_its_eligible_width(tmp_path, pilots):
    corpus, write = pilots
    for size in ("d768", "d1024"):
        for arm in ARMS:
            write(size, arm, endpoint=True)
    result = scorecard(tmp_path, corpus, verify="d1024")
    tables = {t.name: t.methods for t in result.benchmarks}
    assert "transfer" not in tables["level"] and "transfer" in tables["d1024_level"]
    assert tables["level"]["anchored_log"].mae.value == pytest.approx(0.005)
    gap = tables["contrast"]["anchored_log"].mae
    assert [gap.low, gap.value, gap.high] == pytest.approx([0.004] * 3)
    final = {r.metric: r for r in result.changes if r.size == "d1024" and r.arm == "16g"}
    assert final["gain"].from_128_to_last.value == pytest.approx(0.024)
    assert final["short"].last_to_end.value == pytest.approx(0.0, abs=1e-12)
    assert final["full"].last_to_end_minus_projection.value == pytest.approx(0.012)


def test_wrong_endpoint_identity_is_rejected_even_with_the_same_resume_step(tmp_path, pilots):
    corpus, write = pilots
    write("d768", "4", endpoint=True, run="cg169-d768-65k-x4-534-from384-ffffffff")
    with pytest.raises(ValueError, match="Unverified continuation"):
        scorecard(tmp_path, corpus, verify="d768")
