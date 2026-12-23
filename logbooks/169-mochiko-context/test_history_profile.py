# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .corpus import Example
from .history_profile import compare
from .long_agents import write_panel
from .prefix_swap import _hash


def _panel(tmp_path, documents):
    examples = []
    for source, uid, target, scores in documents:
        examples.append(Example(source, uid, {c: f"history {c}" for c in scores}, target))
    path, corpus = tmp_path / "bits.jsonl", tmp_path / "data.gz"
    digest = write_panel(corpus, examples)
    with path.open("w") as output:
        for ex, (_, _, _, scores) in zip(examples, documents, strict=True):
            for cap, values in scores.items():
                row = dict(
                    source=ex.source,
                    uid=ex.uid,
                    condition=cap,
                    bits=float(np.sum(values)),
                    token_bits=list(values),
                    n_tokens=len(values),
                    n_bytes=len(ex.target.encode()),
                    dataset_hash=digest,
                    prompt_hash=_hash(ex.prompts[cap]),
                    target_hash=_hash(ex.target),
                    distance=None,
                    needles=None,
                    greedy_exact=None,
                )
                output.write(json.dumps(row) + "\n")
    return path, corpus


def test_discounts_only_observed_evidence_and_resets_at_exact_token_boundaries(tmp_path):
    recent = np.ones(67)
    full = recent.copy()
    full[[0, 16, 64]] = 5
    path, corpus = _panel(tmp_path, [("agent", "a", "x" * 67, {"4k": recent, "full": full})])
    rows = {r.token_range: r for r in compare(path, corpus, ("full",), ("agent",))}

    # Each exceptional token moves the next token's log odds down by one bit.
    # All other tokens have equal probabilities and only discount that evidence.
    def contribution(log_odds):
        odds = 2**log_odds
        return (-np.log2((0.5 + odds / 32) / (1 + odds)) - 5) / 67

    initial = contribution(1)
    at16 = contribution(1 - (15 / 16) ** 15)
    at64 = contribution(1 - (15 / 16) ** 63 - (15 / 16) ** 47)
    assert rows["[0,1)"].delta_loss.value == pytest.approx(initial)
    assert rows["[0,1)"].delta_vs_fixed.value == pytest.approx(0, abs=1e-14)
    assert rows["[1,16)"].delta_loss.value == pytest.approx(0, abs=1e-14)
    assert rows["[16,64)"].delta_loss.value == pytest.approx(at16)
    assert rows["[64,end)"].delta_loss.value == pytest.approx(at64)
    all_tokens = rows["all"]
    assert all_tokens.delta_loss.value == pytest.approx(initial + at16 + at64)
    assert all_tokens.delta_vs_fixed.value == pytest.approx(at16 + at64 - 2 * initial)
    assert all_tokens.reset16_minus_native.value == pytest.approx(3 * initial)
    assert all_tokens.reset64_minus_native.value == pytest.approx(2 * initial + at16)
    assert all_tokens.reset64_minus_mixture.value == pytest.approx(initial - at64)


def test_cap_uses_only_recent_and_that_cap_with_separate_nested_comparison(tmp_path):
    losses = {"4k": [1], "8k": [4], "16k": [2], "32k": [1], "full": [3]}
    path, corpus = _panel(tmp_path, [("book", "one", "t", losses)])
    results = {r.cap: r for r in compare(path, corpus, sources=("book",)) if r.token_range == "all"}
    for cap in ("8k", "16k", "32k", "full"):
        native = losses[cap][0]
        mixed = -np.log2((0.5 + 2 * 2.0**-native) / 3)
        assert results[cap].delta_loss.value == pytest.approx(mixed - native)
    nested = -np.log2((0.5 + 2 / 16 + 4 / 4 + 8 / 2 + 16 / 8) / 31)
    comparison = results["full"].delta_vs_nested
    assert comparison is not None
    assert comparison.value == pytest.approx(results["full"].mixture_bpb.value - nested)
    selected = compare(path, corpus, ("4k", "16k", "full"), ("book",))
    assert selected[0].mixture_bpb == results["16k"].mixture_bpb
    assert selected[0].delta_vs_nested is None


def test_all_bytes_denominator_and_paired_domain_draws_include_documents_with_empty_ranges(tmp_path):
    docs = []
    for source, token in (("book", "a"), ("code", "é")):
        for length in (1, 3):
            docs.append((source, str(length), token * length, {"4k": [1] * length, "full": [1] * (length - 1) + [2]}))
    path, corpus = _panel(tmp_path, docs)
    rows = {(r.source, r.token_range): r for r in compare(path, corpus, ("full",))}
    per_doc = -np.log2((0.5 + 2 / 4) / 3) - 2
    assert rows["book", "all"].delta_loss.value == pytest.approx(2 * per_doc / 4)
    assert rows["code", "all"].delta_loss.value == pytest.approx(2 * per_doc / 8)
    combined = rows["book_code", "[1,16)"]
    assert combined.documents == 4 and combined.range_documents == 2
    assert combined.target_bytes == 12 and combined.range_tokens == 4
    assert combined.delta_loss.value == pytest.approx((per_doc / 4 + per_doc / 8) / 2)
    assert combined.delta_loss.low < combined.delta_loss.value < combined.delta_loss.high
    assert rows["book_code", "[64,end)"].delta_loss.value == 0
    # Equal expertise up to the last token makes every paired adaptive-minus-fixed draw zero.
    assert combined.delta_vs_fixed.low == pytest.approx(0.0, abs=1e-14)
    assert combined.delta_vs_fixed.high == pytest.approx(0.0, abs=1e-14)
