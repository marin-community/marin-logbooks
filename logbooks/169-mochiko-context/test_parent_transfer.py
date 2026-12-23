# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .budget_scorecard import ARMS
from .forecast_bands import PARENTS
from .native import stage_model_and_checkpoint
from .parent_transfer import evaluate
from .schedule_end import ENDPOINTS
from .testing_policy import ordinary_panel
from .triple_forecast import RUNS, SIZES

HANDOFF = {"d768": 14769, "d1024": 39512, "d1536": 117386, "d2048": 222836}


@pytest.fixture
def panel(tmp_path):
    docs = [
        (s, str(i), text, {"4k": [1], "16k": [1], "full": [1]})
        for s in ("book", "code")
        for i, text in enumerate(("x", "é!"))
    ]
    path, corpus = ordinary_panel(tmp_path, docs)
    template = [json.loads(line) for line in path.read_text().splitlines()]
    child = {parent: name for name, parent in PARENTS.items()}

    def save(size, t=0, *, outside=3.0):
        i = SIZES.index(size)
        for arm_index, arm in enumerate(ARMS if t else ("4",), start=1):
            if t:
                name = RUNS[size, arm]
                if size == "d768" and t == 512:
                    name = ENDPOINTS[size, arm]
                elif t > 128 and "-128-" in name:
                    name = child[name]
                checkpoint = f"root/grug/{name}/2026.12.23/checkpoints/step-{HANDOFF[size] + t}"
                path = tmp_path / f"cg169-p65-{size}-65x{arm}-u{t}-a.jsonl"
            elif size == "d2048":
                checkpoint = "root/grug/cg169-d2048-16k-x4-2048-gb200-486cb765/2026.12.23/checkpoints/step-222836"
                path = tmp_path / "cg169-l65-d2048-16x4-u2048-a0-a.jsonl"
            else:
                _, checkpoint = stage_model_and_checkpoint(size, "ctx16k")
                path = tmp_path / f"cg169-e65-{size}-16-a.jsonl"
            with path.open("w") as out:
                for original in template:
                    row = dict(original, size=size, stage="ctx65k" if t else "ctx16k", checkpoint=checkpoint)
                    if arm.endswith("g"):
                        row.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
                    n = row["n_bytes"]
                    base = 1.3 - 0.1 * i + 0.02 * (row["source"] == "book") + 0.04 * (n == 3)
                    mid = base - 0.01 * (i + 1)
                    effect = 0.001 * (1, 2, 6, 3)[i] * arm_index if t == 512 else 0
                    if size == "d2048" and 0 < t < 512:
                        effect = t / 8000
                    shift = effect * (1.3 if n == 1 else 0.9)
                    loss = {"4k": base + shift, "16k": mid, "full": mid - 2 * shift if t else outside}
                    row["bits"] = n * loss[row["condition"]]
                    out.write(json.dumps(row) + "\n")

    for size in SIZES:
        save(size)
        if size != "d2048":
            for t in (8, 32, 64, 128, 256, 512):
                save(size, t)
    return corpus, save


def test_parent_only_uses_native_16k_cap_and_reproduces_paired_endpoint_change(tmp_path, panel):
    corpus, save = panel
    for t in (8, 32, 64, 128, 256, 512):
        (tmp_path / f"cg169-p65-d2048-65x4-u{t}-a.jsonl").write_text("sealed")
    blind = evaluate(tmp_path, corpus)
    assert all(row.actual is None for row in blind)
    save("d2048", outside=99)
    save("d2048", 512)
    checked = evaluate(tmp_path, corpus, verify=True)
    assert [r.forecast for r in checked] == [r.forecast for r in blind]
    by_method = {r.method: r for r in checked}
    mean = by_method["parent_mean"]
    assert mean.forecast["4"] == pytest.approx({"4k": 1.043, "full": 0.994, "G4": 0.049})
    assert mean.forecast["16g"]["G4"] == pytest.approx(0.076)
    # D2048 has exactly the mean of the three smaller changes on every document.
    joint = mean.errors["joint"]
    assert joint.mae.high < 1e-12
    assert joint.minus_parent_hold.value == pytest.approx(-0.0225)
    assert joint.minus_parent_hold.low < joint.minus_parent_hold.high < 0
    assert by_method["parent_nearest"].forecast["4"]["full"] == pytest.approx(0.988)
    assert by_method["absolute_nearest"].forecast["4"]["4k"] == pytest.approx(1.146)
    line = np.polyfit(np.log([768, 1024, 1536]), [1.341, 1.242, 1.146], 1)
    assert by_method["log_width"].forecast["4"]["4k"] == pytest.approx(np.polyval(line, np.log(2048)))


def test_pilot_stops_at_selected_anchor_and_secondary_width_omits_larger_rung(tmp_path, panel):
    corpus, save = panel
    for t in (8, 32):
        save("d2048", t)
    (tmp_path / "cg169-p65-d2048-65x4-u64-a.jsonl").write_text("sealed")
    scores = {r.method: r for r in evaluate(tmp_path, corpus, last_anchor=32)}
    assert {k for k in scores if k.startswith("pilot_")} == {"pilot_8", "pilot_32"}
    assert scores["pilot_8"].forecast["4"]["G4"] == pytest.approx(0.052)
    assert scores["pilot_32"].forecast["4"]["G4"] == pytest.approx(0.061)
    (tmp_path / "cg169-l65-d2048-16x4-u2048-a0-a.jsonl").write_text("sealed")
    for t in (8, 32, 64, 128, 256):
        (tmp_path / f"cg169-p65-d1536-65x4-u{t}-a.jsonl").write_text("sealed")
    secondary = {r.method: r for r in evaluate(tmp_path, corpus, recipient="d1536", verify=True)}
    assert secondary["parent_mean"].forecast["4"]["G4"] == pytest.approx(0.0345)
    assert secondary["parent_mean"].max_error_by_arm["4"] == pytest.approx(0.0135)


def test_rejects_different_16k_history_even_when_4k_and_full_match(tmp_path, panel):
    corpus, _ = panel
    parent = tmp_path / "cg169-l65-d2048-16x4-u2048-a0-a.jsonl"
    rows = [json.loads(line) for line in parent.read_text().splitlines()]
    next(r for r in rows if r["condition"] == "16k")["prompt_hash"] = "wrong"
    parent.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        evaluate(tmp_path, corpus)
