# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import numpy as np
import pytest

from .conditional_bias import _conditional_record
from .conditional_ensemble import compare as original_policy
from .conditional_report import ARMS
from .corpus import Example
from .entropy_gate import compare, log2_odds
from .long_agents import write_panel
from .measure import Trial


@pytest.mark.parametrize("beta", [0.5, -0.5])
def test_current_label_and_future_predictors_cannot_change_current_weight(beta):
    rng = np.random.default_rng(169)
    losses = rng.uniform(0.5, 3, (2, 33))
    entropy = rng.uniform(0, 6, (2, 33))
    odds = log2_odds(losses, entropy, beta)
    for i in (0, 1, 16, 32):
        changed, future = losses.copy(), entropy.copy()
        changed[1, i:] += 3
        future[:, i + 1 :] = 0
        alternate = log2_odds(changed, future, beta)
        np.testing.assert_array_equal(odds[: i + 1], alternate[: i + 1])


def _panel(tmp_path, caps):
    examples = [
        Example(source, str(n), {c: c for c in caps}, "x" * n)
        for source, n in (("book", 20), ("book", 30), ("code", 40))
    ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, examples)
    rows = []
    # The corrected full view wins on the first 16 tokens, then loses.
    for ex in examples:
        for cap in caps:
            trial = Trial(ex, cap, [1, 2, 3], [4] * 20)
            native = np.full(24, 2.0)
            extra = np.zeros((24, len(ARMS) + 1))
            extra[:20, -1] = {"4k": 5, "16k": 5, "32k": 6, "full": 1}[cap]
            extra[20:] = 999
            if cap == "full":
                extra[:20, tuple(ARMS).index("primary")] = [-1] * 16 + [1] * 4
            row = _conditional_record(
                trial,
                -native * math.log(2),
                extra,
                guard=0,
                temperature=16,
                token_losses=True,
                entropy_coefficient=0.25,
            )
            row.update(dataset_hash=digest, checkpoint="tiny")
            rows.append(row)
    scores = tmp_path / "scores"
    scores.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    return scores, corpus


def _reference(beta):
    # Direct probability-space oracle. The four-bit entropy gap clips to two.
    evidence = 0.0
    bits = []
    for longer in [1] * 16 + [3] * 4:
        odds = 2 ** (1 + evidence + 2 * beta)
        bits.append(-math.log2((0.25 + odds * 2**-longer) / (1 + odds)))
        evidence = evidence * 15 / 16 + (2 - longer) / 4
    return np.array(bits)


@pytest.mark.parametrize("caps", [("4k", "full"), ("4k", "16k", "32k", "full")])
def test_gated_loss_matches_probability_oracle_and_frozen_policy_with_paired_ranges(tmp_path, caps):
    scores, corpus = _panel(tmp_path, caps)
    original = {
        r.source: r for r in original_policy(scores, corpus, guard=0) if r.method == "both" and r.coefficient == 0.25
    }
    rows = {(r.source, r.beta): r for r in compare(scores, corpus, 0.25)}
    for source, row in original.items():
        frozen = rows[source, 0.0]
        assert frozen.full == row.full
        assert frozen.g4 == row.gain
    factor = (2 / 50 + 1 / 40) / 2
    for beta in (0.5, -0.5):
        row = rows["book_code", beta]
        change = _reference(beta) - _reference(0)
        assert row.full.value == pytest.approx(_reference(beta).sum() * factor)
        assert row.delta_4k.value == 0
        assert row.delta_g4.value == pytest.approx(-change.sum() * factor)
        assert row.delta_full_first16.value == pytest.approx(change[:16].sum() * factor)
        assert row.delta_full_after16.value == pytest.approx(change[16:].sum() * factor)
        assert row.delta_full_first16.value + row.delta_full_after16.value == pytest.approx(row.delta_full.value)
        if "16k" in caps:
            assert row.delta_g16 is not None
            assert row.delta_g16.value == pytest.approx(row.delta_g4.value)
        else:
            assert row.delta_g16 is row.delta_16k is row.delta_32k is None


def test_wrong_arm_or_token_alignment_cannot_enter_the_gate(tmp_path):
    scores, corpus = _panel(tmp_path, ("4k", "full"))
    with pytest.raises(ValueError, match="entropy-coefficient"):
        compare(scores, corpus, 0.125)
    rows = [json.loads(line) for line in scores.read_text().splitlines()]
    rows[-1]["conditional"]["entropy_bits"].pop()
    scores.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="predictive entropy"):
        compare(scores, corpus, 0.25)
