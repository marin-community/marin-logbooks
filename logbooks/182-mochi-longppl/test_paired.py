# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
from importlib import import_module

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from .paired import CELLS, SELECTORS, Panel, analysis, compare, equal_domains, paired_draws, partition, ref, summarize

write_panel = import_module("logbooks.169-mochiko-context.long_agents").write_panel


def _tokenizer(merges):
    vocab = sorted(pre_tokenizers.ByteLevel.alphabet()) + [x + y for x, y in merges]
    backend = Tokenizer(models.BPE({s: i for i, s in enumerate(vocab)}, merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _scores(root, ex, dataset, checkpoint, losses):
    path = root / f"{checkpoint}.jsonl"
    with path.open("w") as out:
        for cap, bits in zip(("4k", "64k", "full"), losses, strict=True):
            row = dict(
                source=ex.source,
                uid=ex.uid,
                dataset_hash=dataset,
                target_hash=hashlib.sha256(ex.target.encode()).hexdigest(),
                prompt_hash=hashlib.sha256(ex.prompts[cap].encode()).hexdigest(),
                condition=cap,
                checkpoint=checkpoint,
                size={"q": "35B-A3B", "m": "d6144"}.get(checkpoint, "d768"),
                stage="qwen" if checkpoint == "q" else "ctx262k",
                bits=sum(bits),
                first_bits=bits[0],
                token_bits=bits,
                n_bytes=len(ex.target.encode()),
                n_tokens=len(bits),
                distance=None,
                needles=None,
                greedy_exact=None,
            )
            out.write(json.dumps(row) + "\n")
    return path


def test_disagreement_keeps_exact_merged_unicode_and_rejects_boundary_thresholds(tmp_path):
    ex = ref.Example("book", "1", {"4k": "x", "64k": "yx", "full": "zyx"}, "ABéXYZ")
    corpus = tmp_path / "corpus.gz"
    digest = write_panel(corpus, [ex])
    threshold = 2 / math.log(2)
    # Qwen merges AB. Both select é, only Qwen selects X, only Mochi selects Y.
    # Z misses at exactly two nats of gain, X misses at exactly two nats of loss.
    q = _scores(tmp_path, ex, digest, "q", [[1] * 5, [6, 6, 6, 1, threshold], [1, 1, 1, 1, 0]])
    m = _scores(tmp_path, ex, digest, "m", [[1] * 6, [6, 6, 6, 8, 6, 1], [1, 1, 1, threshold, 1, 1]])
    a = _scores(tmp_path, ex, digest, "a", [[3] * 6, [3] * 6, [1] * 6])
    b = _scores(tmp_path, ex, digest, "b", [[4] * 6, [4] * 6, [2, 2, 1, 2, 0, 1]])
    tokenizers = (_tokenizer([("A", "B"), ("Ã", "©")]), _tokenizer([("Ã", "©")]), None, None)
    panels = [Panel("book", corpus, q, m)]
    candidates = {"parent": [a], "later": [b]}
    out = compare(panels, candidates, "64k", tokenizers=tokenizers)["outcomes"]["book"]
    json.dumps(out, allow_nan=False)
    counts = out["counts"]
    assert [counts[f"{g}_tokens"] for g in CELLS] == [1, 1, 1, 1]
    assert counts["both_bytes"] == 2 and counts["aligned_bytes"] == 5
    assert counts["qwen_unmatched_picks"] == 1 and counts["mochi_unmatched_picks"] == 2
    assert counts["qwen_only_rejected_full"] == 1 and counts["mochi_only_rejected_gain"] == 1
    assert out["overlap"]["jaccard"]["value"] == pytest.approx(1 / 3)
    levels = {k: g["levels"]["later"] for k, g in out["groups"].items()}
    assert levels["qwen_only"]["longppl"]["value"] == pytest.approx(4)
    assert levels["mochi_only"]["longppl"]["value"] == pytest.approx(1)
    assert sum(levels[k]["gain_contrib_bpb"]["value"] for k in (*CELLS, "unaligned")) == pytest.approx(16 / 7)
    gaps = {k: g["qwen_minus_mochi"] for k, g in out["groups"].items()}
    assert gaps["qwen_only"]["full_nats"]["value"] == pytest.approx(math.log(2) - 2)
    total = sum(gaps[k]["gain_contrib_bpb"]["value"] for k in (*CELLS, "unaligned"))
    assert total == pytest.approx(gaps["all"]["gain_contrib_bpb"]["value"])
    change = out["qwen_only_minus_mochi_only_change"]["later"]
    assert change["full_nats"]["value"] == pytest.approx(2 * math.log(2))
    assert change["gain_nats"]["value"] == pytest.approx(-2 * math.log(2))
    assert compare(panels, candidates, "4k", tokenizers=tokenizers)["outcomes"]["book"]["counts"]["union_tokens"] == 0
    bad = json.loads(b.read_text().splitlines()[1])
    bad["prompt_hash"] = "different"
    lines = b.read_text().splitlines()
    lines[1] = json.dumps(bad)
    b.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        compare(panels, candidates, "64k", tokenizers=tokenizers)


def test_paired_domains_use_equal_weight_and_skip_missing_conditional_denominators():
    def example(n, full, picked):
        selector = np.tile([6 if picked else 1, 1], (n, 1))
        model = np.tile([6, full], (n, 1))
        return partition([np.arange(n) + 1] * 4, [selector, selector, model, model + np.array([0, 1])])

    book = paired_draws("book", [example(1, 0, True), example(2, 1, False)])
    code = paired_draws("code", [example(3, 2, True), example(9, 4, True)])
    out = summarize(equal_domains([book, code]), [*SELECTORS, "parent", "later"])
    subset = out["groups"]["both"]
    loss = subset["levels"]["parent"]["full_nats"]
    assert loss["value"] == pytest.approx(1.75 * math.log(2))
    assert subset["levels"]["parent"]["longppl"]["value"] == pytest.approx(2**1.75)
    assert 0 < loss["valid_draws"] < analysis.RESAMPLES
    delta = subset["minus_reference"]["later"]["full_nats"]
    assert (delta["low"], delta["high"]) == pytest.approx([math.log(2)] * 2)
    assert out["groups"]["mochi_only"]["levels"]["parent"]["gain_nats"] is None
    assert out["groups"]["neither"]["levels"]["later"]["gain_contrib_bpb"]["valid_draws"] == analysis.RESAMPLES


def test_no_alignment_excludes_all_picks_and_retains_unaligned_gain():
    document = partition([np.array([2]), np.array([1, 2])], [np.array([[6, 1]]), np.array([[5, 1], [5, 1]])])
    out = summarize(paired_draws("book", [document]), list(SELECTORS))
    assert out["overlap"]["jaccard"] is None and out["overlap"]["mochi_retained_share"]["value"] == 0
    assert out["groups"]["unaligned"]["levels"]["mochi"]["gain_contrib_bpb"]["value"] == 4
    assert out["groups"]["union"]["levels"]["mochi"]["longppl"] is None
    json.dumps(out, allow_nan=False)


def test_extra_candidate_cannot_shift_selection_by_retokenizing():
    # The selectors agree that the last two bytes form one token. A third
    # tokenizer merging the first two would silently change that cohort.
    with pytest.raises(ValueError, match="boundaries differ"):
        partition(
            [np.array([1, 2, 4]), np.array([2, 4]), np.array([2, 3, 4])],
            [np.array([[1, 1], [1, 1], [8, 1]]), np.array([[1, 1], [8, 1]]), np.ones((3, 2))],
        )
