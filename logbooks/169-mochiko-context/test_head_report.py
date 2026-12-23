# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from .corpus import Example
from .head_report import ARMS, RATES, compare, select_rate
from .measure import Trial, _record


@pytest.fixture
def panel(tmp_path):
    prompts = {name: name for name in ("4k", "16k", "32k", "full")}
    examples = [
        Example("book", "a", prompts, "x"),
        Example("book", "b", prompts, "yé"),
        Example("code", "a", prompts, "z" * 20),
    ]
    corpus, scores = tmp_path / "corpus.gz", tmp_path / "scores"
    data = "".join(json.dumps(asdict(ex)) + "\n" for ex in examples).encode()
    corpus.write_bytes(gzip.compress(data))
    rows = []
    for ex in examples:
        n = len(ex.target.encode())
        # Larger steps lower full loss but hurt 4K, 16K or the gain, respectively.
        full = np.array([-0.01 * n, -0.4 if ex.source == "book" else -0.1 * n, -0.2 * n, -0.23 * n, -0.28 * n])
        changes = {
            "4k": np.array([0, 0, 0.001, 0, -0.35]) * n,
            "16k": np.array([0, 0, 0, 0.001, -0.11]) * n,
            "32k": full / 2,
            "full": full,
        }
        for cap, delta in changes.items():
            row = _record(Trial(ex, cap, [1, 2, 3], [4]), np.array([-n * np.log(2)]), None, False)
            row.update(
                dataset_hash=hashlib.sha256(data).hexdigest(),
                checkpoint="test",
                head_step=dict(
                    guard=0,
                    arms=ARMS,
                    rates=RATES,
                    count=2,
                    mean_squared_norm=2.0,
                    delta_bits=np.stack([delta, delta + 0.02 * n]).tolist(),
                ),
            )
            rows.append(row)
    scores.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return scores, corpus


def test_selection_weights_domains_equally_and_pairs_intercept_by_document(panel):
    results = compare(*panel, guard=0)
    rate = select_rate(results)
    assert rate == pytest.approx(819.2)
    assert select_rate([r for r in results if r.rate > 819.2]) is None
    by_source = {r.source: r for r in results if r.arm == "head" and r.rate == rate}
    book = by_source["book"]
    assert book.delta_full.value == pytest.approx(-0.2)
    assert book.delta_full.low < book.delta_full.high
    pooled = by_source["book_code"]
    assert pooled.full.value == pytest.approx(0.85)
    assert pooled.delta_gain.value == pytest.approx(0.15)
    assert pooled.delta_32k.value == pytest.approx(-0.075)
    assert pooled.full_minus_intercept.low == pytest.approx(-0.02)
    assert pooled.full_minus_intercept.high == pytest.approx(-0.02)


def test_report_excludes_first_scored_successor_from_training_pairs(panel):
    scores, corpus = panel
    rows = list(map(json.loads, scores.read_text().splitlines()))
    rows[0]["head_step"]["count"] = rows[0]["prompt_tokens"]
    scores.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Invalid prompt normalization"):
        compare(scores, corpus, guard=0)
