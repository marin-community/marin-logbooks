# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .analysis import RESAMPLES, SEED, SOURCES
from .conditional_bias import _conditional_record
from .conditional_ensemble import _panel, _samples, _token_losses, _variants, compare
from .conditional_report import ARMS
from .corpus import Example
from .long_agents import write_panel
from .measure import Trial

NATIVE = {"4k": [3, 2, 4], "16k": [4, 2, 1], "32k": [2, 1, 5], "full": [1, 3, 2]}
CORRECTED = {"4k": [2, 2, 4], "16k": [3, 2, 1], "32k": [1, 1, 5], "full": [2, 1, 1]}


def _row(ex, cap, *, token_losses=True):
    trial = Trial(ex, cap, [1, 2, 3], [4, 5, 6])
    # A large fourth value tests that right padding enters neither totals nor the mixture.
    native = np.array([*NATIVE[cap], 90.0])
    changes = np.zeros((4, len(ARMS)))
    changes[:3, tuple(ARMS).index("primary")] = CORRECTED[cap] - native[:3]
    # The other arm saves 0.01 BPB on every document in both views.
    changes[0, tuple(ARMS).index("blend_0125")] = -0.01 * len(ex.target.encode())
    changes[3] = 99
    return _conditional_record(trial, -native * math.log(2), changes, guard=0, temperature=32, token_losses=token_losses)


def _mixture(short, longer):
    # Direct probability-space oracle. The full-view prior odds are two to one.
    total = evidence = 0.0
    for a, b in zip(short, longer, strict=True):
        odds = 2 ** (1 + evidence)
        total -= math.log2((2**-a + odds * 2**-b) / (1 + odds))
        evidence = 0.9375 * evidence + 0.25 * (a - b)
    return total


@pytest.fixture
def panel(tmp_path):
    prompts = {cap: cap for cap in NATIVE}
    examples = [
        Example("book", "a", prompts, "cat"),
        Example("book", "b", prompts, "échoes"),
        Example("code", "a", prompts, "x" * 20),
    ]
    data = "".join(json.dumps(asdict(ex)) + "\n" for ex in examples).encode()
    corpus = tmp_path / "panel.gz"
    corpus.write_bytes(gzip.compress(data))
    rows = []
    for ex in examples:
        for cap in prompts:
            row = _row(ex, cap)
            row.update(checkpoint="tiny", dataset_hash=hashlib.sha256(data).hexdigest())
            rows.append(row)
    return tmp_path / "scores", corpus, rows


def _results(path, corpus, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    results = compare(path, corpus, guard=0, temperature=32)
    return {(r.source, r.method, r.coefficient): r for r in results}


def test_token_mode_preserves_ordinary_totals_and_strips_padding():
    ex = Example("book", "a", {"4k": "test"}, "cat")
    plain = _row(ex, "4k", token_losses=False)
    detailed = _row(ex, "4k")
    np.testing.assert_allclose(detailed.pop("token_bits"), NATIVE["4k"])
    changes = np.asarray(detailed["conditional"].pop("token_delta_bits"))
    assert changes.shape == (3, len(ARMS))
    np.testing.assert_allclose(changes.sum(axis=0), list(plain["conditional"]["delta_bits"].values()))
    assert detailed == plain


def test_both_corrected_histories_weight_current_tokens_using_only_past_evidence(panel):
    rows = _results(*panel)
    # Each book contributes one target, pooled over ten bytes. Code contributes twenty bytes.
    factor = (2 / 10 + 1 / 20) / 2
    native = rows["book_code", "native", 0]
    bias = rows["book_code", "bias", 0.25]
    ensemble = rows["book_code", "ensemble", 0]
    both = rows["book_code", "both", 0.25]
    assert native.gain.value == pytest.approx(3 * factor)
    assert bias.delta_full.value == pytest.approx(-2 * factor)
    assert bias.delta_gain.value == pytest.approx(factor)
    assert ensemble.delta_4k.value == 0
    mix = _mixture(NATIVE["4k"], NATIVE["full"])
    adjusted = _mixture(CORRECTED["4k"], CORRECTED["full"])
    assert ensemble.full.value == pytest.approx(mix * factor)
    assert both.full.value == pytest.approx(adjusted * factor)
    assert both.short.value == pytest.approx(8 * factor)
    assert both.gain.value == pytest.approx((8 - adjusted) * factor)
    assert both.full_minus_ensemble.value == pytest.approx((adjusted - mix) * factor)
    for cap, estimate in [("16k", both.delta_16k), ("32k", both.delta_32k)]:
        expected = _mixture(CORRECTED["4k"], CORRECTED[cap]) - sum(NATIVE[cap])
        assert estimate.value == pytest.approx(expected * factor)
    # Pairing leaves a constant contrast even though the book byte counts differ.
    weak = rows["book_code", "both", 0.125]
    assert weak.full.low < weak.full.high
    assert weak.full_minus_ensemble.low == pytest.approx(-0.01)
    assert weak.full_minus_ensemble.high == pytest.approx(-0.01)


def test_optional_caps_never_enter_the_full_mixture(panel):
    path, corpus, rows = panel
    before = _results(path, corpus, rows)
    pair = _results(path, corpus, [row for row in rows if row["condition"] in ("4k", "full")])
    for key, row in pair.items():
        assert row.delta_16k is None and row.delta_32k is None
        assert row.full == before[key].full
        assert row.delta_gain == before[key].delta_gain


@pytest.mark.parametrize(
    ("count", "caps"), [(24, ("4k", "64k", "full")), (72, ("4k", "16k", "32k", "64k", "128k", "full"))]
)
def test_262k_book_pairs_share_every_bootstrap_draw_and_reuse_only_4k(tmp_path, count, caps):
    corpus, scores = tmp_path / "books.gz", tmp_path / "scores"
    prompts = {cap: cap for cap in caps}
    books = [Example("book", f"{i:03}", prompts, "x" * (3 + i % 11)) for i in range(count)]
    digest = write_panel(corpus, books)
    rng = np.random.default_rng(73)
    native = rng.uniform(1, 5, (count, len(caps), 3))
    adjusted = native + rng.uniform(-0.7, 0.7, native.shape)
    rows = []
    for i, book in enumerate(books):
        for j, cap in enumerate(caps):
            trial = Trial(book, cap, [1, 2, 3], [4, 5, 6])
            delta = np.zeros((3, len(ARMS)))
            delta[:, tuple(ARMS).index("primary")] = adjusted[i, j] - native[i, j]
            row = _conditional_record(
                trial, -native[i, j] * math.log(2), delta, guard=0, temperature=16, token_losses=True
            )
            row.update(checkpoint="tiny", dataset_hash=digest)
            rows.append(row)
    rng.shuffle(rows)
    scores.write_text("".join(json.dumps(row) + "\n" for row in rows))

    # Independently enumerate the two-view policies and use a single draw
    # matrix for all six views, including each differently sized book.
    bootstrap = np.random.default_rng([SEED, SOURCES.index("book")])
    draws = np.vstack((np.ones(count), bootstrap.multinomial(count, np.full(count, 1 / count), size=RESAMPLES)))
    sizes = np.array([len(book.target.encode()) for book in books])
    mixed = np.array([[_mixture(doc[0], view) for view in doc] for doc in adjusted])
    expected = draws @ mixed / (draws @ sizes[:, None])
    baseline = draws @ native.sum(axis=-1) / (draws @ sizes[:, None])
    base, sources, windows = _panel(scores, corpus, 0)
    policies = _variants(base, *_token_losses(scores, base, guard=0, temperature=16))
    sample = _samples(base, sources, windows, [base, policies["both", 0.25]])["book"]
    for j, cap in enumerate(caps):
        np.testing.assert_allclose(sample[cap][:, 0], baseline[:, j], atol=1e-12, rtol=0)
        np.testing.assert_allclose(sample[cap][:, 1], expected[:, j], atol=1e-12, rtol=0)

    def check(estimate, values):
        np.testing.assert_allclose(
            [estimate.value, estimate.low, estimate.high],
            [values[0], *np.quantile(values[1:], [0.025, 0.975])],
            atol=1e-12,
            rtol=0,
        )

    result = next(r for r in compare(scores, corpus, guard=0) if r.method == "both" and r.coefficient == 0.25)
    k = caps.index("64k")
    delta = expected - baseline
    check(result.bpb_64k, expected[:, k])
    check(result.delta_64k, delta[:, k])
    check(result.g64, expected[:, k] - expected[:, -1])
    check(result.delta_g64, delta[:, k] - delta[:, -1])
    if "128k" in caps:
        check(result.bpb_128k, expected[:, caps.index("128k")])
        check(result.delta_128k, delta[:, caps.index("128k")])
    else:
        assert result.bpb_128k is result.delta_128k is None


@pytest.mark.parametrize("field", ["native", "correction", "checkpoint", "prompt"])
def test_inconsistent_losses_or_input_identity_cannot_enter_the_ensemble(panel, field):
    path, corpus, rows = panel
    if field == "native":
        rows[0]["token_bits"][0] += 1
    elif field == "correction":
        rows[0]["conditional"]["token_delta_bits"][0][0] += 1
    elif field == "checkpoint":
        rows[0]["checkpoint"] = "another"
    else:
        rows[0]["prompt_hash"] = "different"
    with pytest.raises(ValueError, match=r"Inconsistent|Mixed checkpoint|differs from corpus"):
        _results(path, corpus, rows)
