# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from . import test_budget_scorecard
from .budget_scorecard import ARMS, PARENTS, PILOTS
from .recipe_transfer import scorecard
from .schedule_end import ENDPOINTS

panel = test_budget_scorecard.panel


@pytest.fixture
def pilots(panel):
    corpus, save = panel
    children = {parent: child for child, parent in PARENTS.items()}
    for size in ("d768", "d1024", "d2048"):
        for i, arm in enumerate(ARMS):
            change = 0.015 if size == "d1024" else 0.01 * i
            shift = 0.04 if size == "d1024" else 0

            def gain(t, doc, start=0.2 + i * 0.03, delta=change, domain=shift):
                if t == 128:
                    return start
                # Common document noise cancels only with paired draws. The opposite
                # d1024 domain shifts cancel only when domains are averaged before MAE.
                noise = -0.003 if doc.uid == "1" else 0.001
                return start + (t / 256) * (delta + noise + (domain if doc.source == "book" else -domain))

            save(size, arm, (128,), gain)
            later = children.get(PILOTS[size, arm])
            save(size, arm, (256,), gain, run=later)
            save(size, arm, (512,), gain, run=ENDPOINTS[size, arm] if size == "d768" else later)
    return corpus, save


def test_common_change_and_recipe_specific_change_use_identical_held_out_trials(tmp_path, pilots):
    corpus, _ = pilots
    tables = {r.name: r for r in scorecard(tmp_path, corpus)}
    # At 256 the four d768 changes are [0, .01, .02, .03]. All d1024
    # arms grow .015. The four d2048 arms repeat the d768 pattern.
    first = tables["d1024_u256_level"].methods
    assert first["mean_all"].mae.value == pytest.approx(0, abs=1e-12)
    assert first["mean_others"].mae.value == pytest.approx(0.01 / 3)
    paired = first["mean_all"].primary_minus_method
    assert [paired.low, paired.value, paired.high] == pytest.approx([0.01] * 3)
    assert first["hold"].mae.low < first["hold"].mae.high

    # Changes double at 512. Each width gets equal weight across both horizons.
    levels = tables["level"]
    assert levels.trials == 16
    assert levels.methods["hold"].mae.value == pytest.approx(0.0225)
    assert levels.methods["same"].mae.value == pytest.approx(0.015)
    assert levels.methods["mean_all"].mae.value == pytest.approx(0.0075)
    assert levels.methods["mean_others"].mae.value == pytest.approx(0.01)


def test_contrasts_cancel_common_change_and_exclude_each_own_recipe_separately(tmp_path, pilots):
    corpus, _ = pilots
    for size in ("d768", "d1024", "d2048"):
        (tmp_path / f"cg169-p65-{size}-65x4-u512-a.jsonl").write_text("outside horizon")
    tables = {r.name: r for r in scorecard(tmp_path, corpus, through=256)}
    # Transferring the same-arm changes overestimates the d1024 treatment
    # differences by .01, .02 and .03. Leave-one-out reverses and thirds them.
    first = tables["d1024_u256_contrast"].methods
    assert first["same"].mae.value == pytest.approx(0.02)
    assert first["mean_others"].mae.value == pytest.approx(0.02 / 3)
    assert first["mean_all"].mae.value == pytest.approx(0, abs=1e-12)
    contrasts = tables["contrast"]
    assert contrasts.trials == 6
    for method in ("hold", "mean_all"):
        assert contrasts.methods[method].mae.value == pytest.approx(0.01)
    assert contrasts.methods["mean_others"].mae.value == pytest.approx((0.02 + 0.02 / 3) / 2)


def test_d768_512_must_come_from_the_exact_384_continuation(tmp_path, pilots):
    corpus, save = pilots
    save("d768", "4", (512,), lambda t, doc: 0.2, run="cg169-d768-65k-x4-534-from384-ffffffff")
    with pytest.raises(ValueError, match="Unverified continuation"):
        scorecard(tmp_path, corpus)
