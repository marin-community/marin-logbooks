# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from math import sqrt

import pytest

from .corpus import Example
from .forecast import ACTIVE
from .long_agents import write_panel
from .prefix_swap import _hash
from .width_effect import fit


@pytest.fixture
def panel(tmp_path):
    examples = [
        Example(source, str(n), {"4k": "suffix", "full": "prefix suffix"}, token * n)
        for source, token in (("book", "a"), ("code", "é"))
        for n in (1, 3)
    ]
    corpus = tmp_path / "sample.gz"
    digest = write_panel(corpus, examples)

    def scores(size, arm, coefficient, *, extra=0.0, lr=""):
        start = {"d512": 5083, "d768": 14769, "d2048": 222836}[size]
        variant = "-p2048" if size == "d2048" else ""
        variant += "-growing" if arm == 16 else ""
        if size == "d2048":
            variant += lr + "-gb200"
        run = f"cg169-{size}-65k-x{arm}-128{variant}-12345678"
        path = tmp_path / f"{run}.jsonl"
        with path.open("w") as f:
            for doc in examples:
                n = len(doc.target.encode())
                effect = coefficient * n / sqrt(ACTIVE[size])
                for condition, prompt in doc.prompts.items():
                    delta = 0.01 * effect if condition == "4k" else -0.02 * effect - extra
                    row = dict(
                        source=doc.source,
                        uid=doc.uid,
                        condition=condition,
                        size=size,
                        stage="ctx65k",
                        checkpoint=f"root/{run}/version/checkpoints/step-{start + 128}",
                        bits=(1 + delta) * n,
                        n_bytes=n,
                        n_tokens=1,
                        target_hash=_hash(doc.target),
                        prompt_hash=_hash(prompt),
                        dataset_hash=digest,
                        distance=None,
                        needles=None,
                        greedy_exact=None,
                    )
                    f.write(json.dumps(row) + "\n")
        return path

    donors = [(scores(size, 4, 0), scores(size, 16, c)) for size, c in (("d512", 1), ("d768", 3))]
    return corpus, donors, scores


def test_backtest_and_verification_share_documents_and_exclude_target_from_fit(panel):
    corpus, donors, scores = panel
    blind = fit(corpus, donors, "d2048", 128)
    backtest, forecast = [r for r in blind if r.domain == "book_code" and r.metric == "gain"]
    # Byte-weighted mean lengths are 2.5 and 5.0. Only d512 contributes to the backtest.
    assert backtest.forecast.value == pytest.approx(0.03 * 3.75 / sqrt(ACTIVE["d768"]))
    assert backtest.actual.value == pytest.approx(3 * backtest.forecast.value)
    assert forecast.actual is None
    assert forecast.last == backtest.actual
    assert forecast.forecast.low < forecast.forecast.high

    check = (scores("d2048", 4, 0, lr="-lr0p31648"), scores("d2048", 16, 2, extra=0.0003, lr="-lr0p31648"))
    verified = fit(corpus, donors, "d2048", 128, verify=check)
    rows = {r.metric: r for r in verified if r.target == "d2048" and r.domain == "book_code"}
    assert rows["gain"].forecast == forecast.forecast
    expected = 2 * 3.75 / sqrt(ACTIVE["d2048"])
    assert rows["short"].forecast.value == pytest.approx(0.01 * expected)
    assert rows["full"].forecast.value == pytest.approx(-0.02 * expected)
    assert rows["gain"].forecast.value == pytest.approx(0.03 * expected)
    # All document effects cancel under paired resampling, leaving the injected shift.
    error = rows["gain"].error
    assert [error.low, error.value, error.high] == pytest.approx([-0.0003] * 3)
    assert rows["gain"].absolute_error_minus_last.high < 0
    assert rows["gain"].absolute_error_minus_zero.value == pytest.approx(-0.03 * expected)


def test_reject_reversed_contrast_leaked_target_and_mismatched_schedule(panel):
    corpus, donors, scores = panel
    with pytest.raises(ValueError, match="Recipe"):
        fit(corpus, [donors[0], donors[1][::-1]], "d2048", 128)
    with pytest.raises(ValueError, match="strictly below"):
        fit(corpus, donors, "d768", 128)
    with pytest.raises(ValueError, match="learning rate"):
        fit(corpus, donors, "d2048", 128, verify=(scores("d2048", 4, 0), scores("d2048", 16, 2, lr="-lr0p31648")))
