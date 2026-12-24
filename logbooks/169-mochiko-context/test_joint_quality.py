# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from . import joint_quality, policy_comparison
from .direct_262 import PILOTS
from .interpolate import Endpoint, Interpolation, Scope
from .temporal_mean import TemporalMean
from .testing_policy import conditional_panel
from .train import DIRECT_65K


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _panel(root, source, *, code_cost=0, weak=False):
    corpus, parent, treatment = conditional_panel(root, source, stage="ctx262k")
    qwen = parent.with_suffix(".qwen")
    prefix = f"root/grug/{PILOTS['d2048']}/2026.12.23/checkpoints"
    steps = [DIRECT_65K["d2048"][1] + offset for offset in (8, 16, 32, 64)]
    endpoints = tuple(Endpoint(f"{prefix}/step-{u}", f"digest-{u}", "master_params") for u in steps)
    mean = TemporalMean(endpoints).metadata()
    blend = Interpolation(endpoints[0], endpoints[-1], 0.62, Scope.ALL).metadata()
    parents, treatments, targets = [], [], []
    for row in map(json.loads, parent.read_text().splitlines()):
        a, cap, n = row["uid"] == "a", row["condition"], row["n_bytes"]
        gap = (0.02 if a else 0.04) if source == "book" else 0.01
        improvement = gap * (0.5 if source == "book" else 1.25)
        short_cost = (0.0012 if a else -0.0003) if source == "book" else code_cost
        shift = n * {"4k": short_cost, "full": -improvement}.get(cap, 0)
        parents.append(dict(row, **mean))
        candidate = dict(row, **blend)
        candidate["token_bits"] = [row["token_bits"][0] + shift, *row["token_bits"][1:]]
        candidate["bits"] += shift
        candidate["first_bits"] += shift
        treatments.append(candidate)

        if weak:
            gap = (-0.02 if a else 0.04) if source == "book" else 0
        bits = row["bits"] + (n * gap if cap == "64k" else 0)
        del row["conditional"], row["tokenizer_revision"]
        targets.append(
            dict(
                row,
                size="2B",
                checkpoint="Qwen/Qwen3.5-2B-Base@" + "a" * 40,
                stage="qwen",
                n_tokens=2,
                token_bits=[bits / 2] * 2,
                first_bits=bits / 2,
                bits=bits,
            )
        )
    _write(parent, parents)
    _write(treatment, reversed(treatments))
    _write(qwen, targets)
    return corpus, parent, treatment, qwen


def test_native_policy_deltas_match_and_fraction_uses_pooled_gaps_on_every_draw(tmp_path):
    panels = [_panel(tmp_path, source) for source in ("book", "code")]
    result = joint_quality.compare(panels)
    for row in policy_comparison.compare(panels, 0.125, stage="ctx262k"):
        if (row.candidate, row.reference) != ("joint_native", "standard_native"):
            continue
        for key, delta in result.outcomes[row.source].difference.items():
            ref = getattr(row, key.lower() if key.startswith("G") else "bpb_" + key)
            assert (delta.value, delta.low, delta.high) == pytest.approx((ref.value, ref.low, ref.high), abs=1e-14)
    books, code, pooled = (result.outcomes[s] for s in ("book", "code", "book_code"))
    assert books.fraction_closed.low == pytest.approx(0.5)
    assert code.fraction_closed.high == pytest.approx(1.25)
    assert code.remaining_gap.value == pytest.approx(-0.0025)
    assert pooled.initial_gap.value == pytest.approx(0.022)
    assert pooled.remaining_gap.value == pytest.approx(0.00725)
    assert pooled.fraction_closed.value == pytest.approx(0.01475 / 0.022)
    assert (pooled.fraction_closed.low, pooled.fraction_closed.high) == pytest.approx((0.0325 / 0.05, 0.0225 / 0.03))
    assert result.both_sources.passed and 0.72 < result.both_sources.pass_fraction < 0.78


def test_pooled_improvement_cannot_override_the_code_guard(tmp_path, capsys):
    panels = [_panel(tmp_path, "book"), _panel(tmp_path, "code", code_cost=0.0008)]
    joint_quality.main([arg for panel in reversed(panels) for arg in ("--panel", *map(str, panel))])
    result = json.loads(capsys.readouterr().out)
    assert result["outcomes"]["book_code"]["joint"]["passed"]
    assert not result["outcomes"]["code"]["joint"]["passed"]
    assert not result["both_sources"]["passed"] and result["both_sources"]["pass_fraction"] == 0
    assert result["both_sources"]["minimum_margin"]["value"] == pytest.approx(-0.0003)


def test_weak_or_zero_starting_qwen_gap_suppresses_ratio_but_keeps_signed_changes(tmp_path):
    result = joint_quality.compare([_panel(tmp_path, s, weak=True) for s in ("book", "code")])
    books = result.outcomes["book"]
    assert books.initial_gap.value > 0 and books.initial_gap.low < 0
    assert 0 < books.positive_gap_fraction < 1 and books.fraction_closed is None
    assert result.outcomes["code"].fraction_closed is None
    assert result.outcomes["code"].remaining_gap.value == pytest.approx(-0.0125)


@pytest.mark.parametrize(
    ("slot", "field", "value", "message"),
    [
        (1, "temporal_steps", [1, 2, 3, 4], "temporal_mean"),
        (2, "fraction", 0.8, "interpolation"),
        (3, "checkpoint", "Qwen/Qwen3.5-2B-Base@" + "b" * 40, "ordered checkpoints"),
        (3, "prompt_hash", "different", "Different evaluation inputs"),
    ],
)
def test_rejects_mixed_model_identity_or_context(tmp_path, slot, field, value, message):
    panels = [_panel(tmp_path, source) for source in ("book", "code")]
    path = panels[1][slot]
    rows = [dict(row, **{field: value}) for row in map(json.loads, path.read_text().splitlines())]
    _write(path, rows)
    with pytest.raises(ValueError, match=message):
        joint_quality.compare(panels)
