# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from .analysis import Estimate
from .attribution import compare, token_ends
from .corpus import Example
from .long_agents import write_panel


def _tokenizer(merges):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet()) + [x + y for x, y in merges]
    backend = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _scores(path, digest, docs, gains):
    with path.open("w") as stream:
        for ex, gain in zip(docs, gains, strict=True):
            for condition, prompt in ex.prompts.items():
                bits = np.ones(len(gain))
                if condition == "4k":
                    bits += gain
                row = dict(
                    source=ex.source,
                    uid=ex.uid,
                    condition=condition,
                    n_bytes=len(ex.target.encode()),
                    n_tokens=len(bits),
                    token_bits=bits.tolist(),
                    bits=float(bits.sum()),
                    first_bits=float(bits[0]),
                    prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                    target_hash=hashlib.sha256(ex.target.encode()).hexdigest(),
                    dataset_hash=digest,
                    checkpoint=path.name,
                    distance=None,
                    needles=None,
                    greedy_exact=None,
                )
                stream.write(json.dumps(row) + "\n")
    return path


def test_shared_boundaries_charge_each_bit_once_and_include_previous_target_segments(tmp_path):
    # Reference splits the accent and candidate merges it. The second ABCD is
    # already teacher-forced, so recent wins despite the match in distant history.
    docs = [Example("book", "1", {"4k": "?#ZZ", "full": "!ABCD!YZ?#ZZ"}, "ABCDéABCDxYZ")]
    left, right = _tokenizer([]), _tokenizer([("A", "B"), ("C", "D"), ("Ã", "©")])
    np.testing.assert_array_equal(token_ends(left, docs[0].target), np.arange(1, 14))
    np.testing.assert_array_equal(token_ends(right, docs[0].target), [2, 4, 6, 8, 10, 11, 12, 13])
    panel = tmp_path / "panel.gz"
    digest = write_panel(panel, docs)
    ref = _scores(tmp_path / "ref", digest, docs, [[0.25] * 13])
    cand = _scores(tmp_path / "cand", digest, docs, [np.arange(1, 9)])
    result = compare(panel, ref, cand, (left, right), sources=("book",), ngrams=(2, 4))
    rows = {(r.ngram, r.anchor, r.category): r for r in result}
    for n in (2, 4):
        for anchor in ("last", "first"):
            parts = [rows[n, anchor, name] for name in ("recent", "distant_only", "other")]
            assert sum(r.byte_share.value for r in parts) == pytest.approx(1)
            assert sum(r.gap.value for r in parts) == pytest.approx(36 / 13 - 0.25)
    distant = rows[2, "last", "distant_only"]
    assert distant.byte_share.value == pytest.approx(5 / 13)
    assert distant.gap.value == pytest.approx((1 + 2 + 8 - 5 * 0.25) / 13)
    assert rows[2, "last", "distant_only_extended"].candidate_gain.value == pytest.approx(2 / 13)
    assert rows[2, "last", "recent_extended"].candidate_gain.value == pytest.approx(5 / 13)
    assert rows[2, "first", "recent"].candidate_gain.value == pytest.approx(5 / 13)
    assert rows[2, "first", "distant_only"].candidate_gain.value == pytest.approx(10 / 13)

    # The opening AB of the first ABCD is now classified with the rest of that
    # distant phrase. The complete second ABCD was previously visible in target.
    spans = compare(panel, ref, cand, (left, right), sources=("book",), ngrams=(2, 4), match="span")
    indexed = {(r.ngram, r.anchor, r.category): r for r in spans}
    for anchor in ("first", "last"):
        assert indexed[4, anchor, "distant_only"].candidate_gain.value == pytest.approx((1 + 2) / 13)
        assert indexed[4, anchor, "recent"].candidate_gain.value == pytest.approx((4 + 5) / 13)
        assert indexed[2, anchor, "distant_only_extended"].candidate_gain.value == pytest.approx((1 + 2) / 13)
        parts = [indexed[4, anchor, name] for name in ("recent", "distant_only", "other")]
        assert sum(r.byte_share.value for r in parts) == pytest.approx(1)
        assert sum(r.gap.value for r in parts) == pytest.approx(rows[4, anchor, "total"].gap.value)


def test_span_matches_cannot_use_current_segment_or_cross_target_start(tmp_path):
    # The first ABAB contains two copies of AB but both are in a single common
    # segment. Only the second ABAB can use the first one as visible evidence.
    # ZZA crosses the prompt boundary and cannot count as a target span.
    docs = [Example("book", "repeat", {"4k": "ZZ", "full": "!ZZAZZ"}, "ABABABAB")]
    left, right = _tokenizer([]), _tokenizer([("A", "B"), ("AB", "AB")])
    panel = tmp_path / "panel.gz"
    digest = write_panel(panel, docs)
    ref = _scores(tmp_path / "ref", digest, docs, [[0] * 8])
    cand = _scores(tmp_path / "cand", digest, docs, [[10, 2]])
    results = compare(panel, ref, cand, (left, right), sources=("book",), ngrams=(2, 3), match="span")
    rows = {(r.ngram, r.anchor, r.category): r for r in results}
    for n in (2, 3):
        for anchor in ("first", "last"):
            assert rows[n, anchor, "other"].gap.value == pytest.approx(10 / 8)
            assert rows[n, anchor, "recent"].gap.value == pytest.approx(2 / 8)


def test_paired_bootstrap_pools_bytes_then_weights_domains_and_rejects_corrupt_losses(tmp_path):
    docs = [
        Example(source, uid, {"4k": "x", "full": "ax"}, uid)
        for source, uid in (("book", "a"), ("book", "bbb"), ("code", "z"), ("agent", "e"))
    ]
    panel = tmp_path / "panel.gz"
    digest = write_panel(panel, docs)
    ref = _scores(tmp_path / "ref", digest, docs, [[0], [1] * 3, [0], [0]])
    cand = _scores(tmp_path / "cand", digest, docs, [[0.5], [1.5] * 3, [1], [0]])
    tok = _tokenizer([])
    rows = compare(panel, ref, cand, (tok, tok))
    natural = next(r for r in rows if r.source == "natural" and r.category == "total")
    assert natural.reference_gain.value == pytest.approx(0.25)
    assert natural.gap == Estimate(0.5, 0.5, 0.5)
    lines = cand.read_text().splitlines()
    lines[2] = json.dumps(dict(json.loads(lines[2]), token_bits=[2.5, 0, 0]))
    cand.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="disagree with aggregate"):
        compare(panel, ref, cand, (tok, tok))
