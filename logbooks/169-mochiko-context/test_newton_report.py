# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import numpy as np
import pytest

from . import conditional_ensemble
from .conditional_report import ARMS
from .corpus import TOKENIZER_REVISION, Example
from .long_agents import write_panel
from .measure import Trial
from .newton_report import compare
from .prompt_newton import Predictions, _record

FIXED = {"4k": [4, 2, 1], "16k": [4, 3, 1], "32k": [2, 4, 1], "full": [2, 3, 2]}
FITTED = {"4k": [4, 1, 1], "16k": [2, 3, 1], "32k": [1, 3, 1], "full": [1, 2, 3]}


def _row(example, cap, digest):
    trial = Trial(example, cap, [1] * 701, [2, 3, 4])
    # Leave a fourth padded prediction whose large loss must disappear.
    native = np.array([[4, 3, 2, 91]])
    fixed = np.zeros((1, 4, len(ARMS)))
    fixed[0, :3, tuple(ARMS).index("blend_0125")] = FIXED[cap] - native[0, :3]
    fitted = np.full((1, 4, 2), 91.0)
    fitted[0, :3] = np.stack((FITTED[cap], FIXED[cap]), axis=1) - native[0, :3, None]
    theta = np.array([[[0.5, 0.0, 0.25, 0.125], [0.125] * 4]])
    row = _record(trial, Predictions(-native * math.log(2), fixed, fitted, theta), 0, 0.125)
    row.update(
        size="tiny",
        stage="ctx65k",
        checkpoint="tiny-checkpoint",
        dataset_hash=digest,
        tokenizer_revision=TOKENIZER_REVISION,
    )
    return row


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def panel(tmp_path):
    prompts = {cap: cap for cap in FIXED}
    examples = [
        Example("book", "a", prompts, "cat"),
        Example("book", "b", prompts, "échoes"),
        Example("code", "a", prompts, "x" * 20),
    ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, examples)
    scores, reference = tmp_path / "newton", tmp_path / "conditional"
    rows = [_row(example, cap, digest) for example in examples for cap in prompts]
    _write(scores, rows)
    _write(reference, [{k: v for k, v in row.items() if k != "newton"} for row in reversed(rows)])
    return corpus, scores, reference, rows


def _mixture(policy, cap):
    evidence = total = 0.0
    for a, b in zip(policy["4k"], policy[cap], strict=True):
        odds = 2 ** (1 + evidence)
        total -= math.log2((2**-a + odds * 2**-b) / (1 + odds))
        evidence = 0.9375 * evidence + 0.25 * (a - b)
    return total


def test_fixed_parity_and_per_document_causal_mixtures_by_cap(panel):
    corpus, scores, reference, _ = panel
    results = compare(scores, corpus, 0.125, reference=reference)
    old = conditional_ensemble.compare(scores, corpus, guard=0)
    control = next(r for r in old if r.method == "both" and r.coefficient == 0.125 and r.source == "book_code")
    row, strong = [r for r in results if r.source == "book_code"]
    assert row.fixed_full == strong.full == control.full
    assert strong.delta_g4.low == strong.delta_g4.high == 0
    # Two book continuations over ten bytes, one code continuation over twenty.
    factor = (2 / 10 + 1 / 20) / 2
    changes = {cap: factor * (_mixture(FITTED, cap) - _mixture(FIXED, cap)) for cap in FIXED}
    assert row.delta_full.value == pytest.approx(changes["full"])
    assert row.delta_4k.value == pytest.approx(changes["4k"])
    assert row.delta_16k.value == pytest.approx(changes["16k"])
    assert row.delta_32k.value == pytest.approx(changes["32k"])
    assert row.delta_g4.value == pytest.approx(changes["4k"] - changes["full"])
    assert row.delta_g16.value == pytest.approx(changes["16k"] - changes["full"])
    summary = row.parameters["full"]
    assert summary.calibrated == 3
    assert summary.mean == [0.5, 0, 0.25, 0.125]
    assert summary.clipped_fraction == [1, 1, 0, 0]


@pytest.mark.parametrize("field", ["checkpoint", "native", "fixed"])
def test_reference_rejects_different_model_or_token_order_even_with_same_totals(panel, field):
    corpus, scores, reference, rows = panel
    if field == "checkpoint":
        for row in rows:
            row["checkpoint"] = "other"
    elif field == "native":
        rows[0]["token_bits"].reverse()
    else:
        rows[0]["conditional"]["token_delta_bits"].reverse()
    _write(reference, rows)
    with pytest.raises(ValueError, match=r"Reference model|token losses differ"):
        compare(scores, corpus, 0.125, reference=reference)


@pytest.mark.parametrize("field", ["bank", "theta", "totals"])
def test_report_rejects_malformed_fit(panel, field):
    corpus, scores, _, rows = panel
    data = rows[-1]["newton"]
    if field == "bank":
        data["bank"] += 1
    elif field == "theta":
        data["theta"][1][0] = np.nan
    else:
        data["token_delta_bits"][2][0] += 1
    _write(scores, rows)
    with pytest.raises(ValueError, match=r"calibration settings|Newton parameters or losses"):
        compare(scores, corpus, 0.125)
