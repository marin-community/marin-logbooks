# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
from dataclasses import asdict

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from .analysis import RESAMPLES
from .corpus import Example
from .long_agents import write_panel
from .reference_tokens import compare


def _tokenizer(merges):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet()) + [x + y for x, y in merges]
    backend = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _scores(path, digest, docs, losses):
    with path.open("w") as stream:
        for ex, pair in zip(docs, losses, strict=True):
            for name, bits in zip(("4k", "full"), pair, strict=True):
                row = dict(
                    checkpoint=path.name,
                    dataset_hash=digest,
                    source=ex.source,
                    uid=ex.uid,
                    condition=name,
                    prompt_hash=hashlib.sha256(ex.prompts[name].encode()).hexdigest(),
                    target_hash=hashlib.sha256(ex.target.encode()).hexdigest(),
                    n_bytes=len(ex.target.encode()),
                    n_tokens=len(bits),
                    bits=sum(bits),
                    first_bits=bits[0],
                    token_bits=bits,
                    distance=None,
                    needles=None,
                    greedy_exact=None,
                )
                stream.write(json.dumps(row) + "\n")
    return path


def test_strict_nats_selection_requires_both_boundaries_and_accounts_for_every_byte(tmp_path):
    docs = [Example("book", "1", {"4k": "x", "full": "yx"}, "ABéXYQ")]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, docs)
    # The selector chooses AB and é. X hits the full threshold, Y hits the
    # gain threshold and Q improves by 2.5 bits, below two nats.
    threshold = 2 / math.log(2)
    picks = [([5, 5, 8, threshold, 3.5], [1, 1, threshold, 0, 1])]
    selector = _scores(tmp_path / "selector", digest, docs, picks)
    reference = _scores(tmp_path / "base", digest, docs, [([0, 0, 4, 5, 2, 1], [0, 0, 3, 2, 2, 2])])
    candidate = _scores(tmp_path / "candidate", digest, docs, [([12, 5, 2, 3, 2], [2, 1, 2, 2, 3])])
    merged = _tokenizer([("A", "B"), ("Ã", "©")])
    split = _tokenizer([("Ã", "©")])
    (row,) = compare(corpus, selector, reference, candidate, (merged, split, merged), sources=("book",))
    assert row.counts["selector_picks"] == 2
    assert row.counts["aligned_tokens"] == 4
    assert row.counts["selected_tokens"] == 1
    assert row.counts["selected_bytes"] == 2
    values = {k: v.value for k, v in row.estimates.items() if v is not None}
    assert values["retained_pick_share"] == 0.5
    assert values["aligned_byte_share"] == pytest.approx(5 / 7)
    assert values["selected_gain_gap_bpb"] == pytest.approx(3 / 7)
    assert values["aligned_unselected_gap_bpb"] == pytest.approx(-2 / 7)
    assert values["unaligned_gap_bpb"] == pytest.approx(10 / 7)
    assert values["all_gain_gap_bpb"] == pytest.approx(11 / 7)
    assert values["selected_reference_full_nats"] == pytest.approx(3 * math.log(2))
    assert values["selected_candidate_recent_nats"] == pytest.approx(5 * math.log(2))
    assert values["aligned_reference_gain_nats"] == pytest.approx(3 / 4 * math.log(2))


def test_zero_picks_count_toward_bpb_but_never_as_zero_loss_tokens(tmp_path):
    docs = [
        Example(source, uid, {"4k": "x", "full": "yx"}, uid)
        for source, uid in (("book", "a"), ("book", "b"), ("code", "cccc"), ("agent", "d"))
    ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, docs)
    picks = [([5], [1]), ([1], [1]), ([5] * 4, [1] * 4), ([1], [1])]
    selector = _scores(tmp_path / "selector", digest, docs, picks)
    base = _scores(tmp_path / "base", digest, docs, [([3] * len(x.uid), [2] * len(x.uid)) for x in docs])
    cand = _scores(tmp_path / "candidate", digest, docs, [([4] * len(x.uid), [1] * len(x.uid)) for x in docs])
    toks = (_tokenizer([]),) * 3
    rows = {r.source: r for r in compare(corpus, selector, base, cand, toks)}
    book, natural = rows["book"], rows["natural"]
    assert 0 < book.valid_draws["selected_full_gap_nats"] < RESAMPLES
    book_gap = book.estimates["selected_gain_gap_bpb"]
    full_gap = book.estimates["selected_full_gap_nats"]
    natural_gap = natural.estimates["selected_gain_gap_bpb"]
    assert book_gap is not None and book_gap.low == 0 and book_gap.high == 2
    assert full_gap is not None and full_gap.high == pytest.approx(-math.log(2))
    assert natural_gap is not None and natural_gap.value == pytest.approx((1 + 2 + 0) / 3)
    assert natural.estimates["selected_reference_full_nats"] is None
    assert natural.valid_draws["selected_full_gap_nats"] == 0
    assert rows["agent"].estimates["retained_pick_share"] is None
    json.dumps(asdict(natural), allow_nan=False)
    with pytest.raises(ValueError, match="distinct"):
        compare(corpus, selector, base, selector, toks)


def test_no_matching_token_spans_retains_the_whole_gap_as_unaligned(tmp_path):
    docs = [Example("agent", "1", {"4k": "x", "full": "yx"}, "AB")]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, docs)
    selector = _scores(tmp_path / "selector", digest, docs, [([5], [1])])
    base = _scores(tmp_path / "base", digest, docs, [([3, 2], [2, 1])])
    cand = _scores(tmp_path / "candidate", digest, docs, [([7], [1])])
    merged = _tokenizer([("A", "B")])
    (row,) = compare(corpus, selector, base, cand, (merged, _tokenizer([]), merged), sources=("agent",))
    values = {k: v.value for k, v in row.estimates.items() if v is not None}
    assert values["retained_pick_share"] == values["selected_gain_gap_bpb"] == 0
    assert values["unaligned_gap_bpb"] == values["all_gain_gap_bpb"] == 2
    assert row.estimates["aligned_reference_full_nats"] is None
