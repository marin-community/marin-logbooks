# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from .conditional_ensemble import RULE
from .corpus import Example
from .history_ensemble import compare as native_compare
from .long_agents import write_panel
from .measure import _record, pack
from .retrieval_ensemble import compare
from .retrieval_view import block_starts, native_rows, trials


def test_binary_bm25_uses_document_frequency_right_alignment_and_term_saturation():
    # The rare second term in the final block outranks frequent matches of
    # the common first term. Include a partial first block to test alignment.
    prefix = [2] * 13
    for i in range(11):
        prefix.extend([1] * (20 - i) + [3] * (492 + i))
    prefix.extend([2] + [3] * 511)
    query = [1] * 255 + [2]
    selected = block_starts(prefix, query, source="book", uid="test")
    assert selected["bm25"] == [13 + i * 512 for i in [0, 1, 2, 3, 4, 5, 6, 11]]
    assert selected["contiguous"] == [13 + i * 512 for i in range(4, 12)]
    assert len(set(selected["random"])) == 8
    assert all((i - 13) % 512 == 0 and i >= 13 for i in selected["random"])
    assert selected["random"] == sorted(selected["random"])
    unmatched = block_starts(prefix, [5] * 256, source="book", uid="test")
    assert unmatched["bm25"] == selected["contiguous"]
    assert unmatched["random"] == selected["random"]


@pytest.fixture(scope="module")
def tokenizer():
    vocab = {c: i + 1 for i, c in enumerate("abcxyé")}
    backend = Tokenizer(models.WordLevel({**vocab, "<bos>": 7}))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    backend.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 7)])
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _example(source, *, recent="b", query="c", target="xxx"):
    distant = "".join(("c" if i % 10 == 0 and i < 80 else "a") * 512 for i in range(118))
    short = recent * 3584 + query * 256
    return Example(source, "same-id", {"4k": short, "full": distant + short}, target)


def test_reread_uses_only_prompt_query_and_the_scored_targets_have_no_bos(tokenizer):
    assert tokenizer.encode("x") == [7, 4]
    ex = _example("book")
    _, groups, selected = trials(tokenizer, [ex])
    assert set(groups) == {(8192, 512)}
    rows = groups[8192, 512]
    expected = [i * 512 for i in range(0, 80, 10)]
    assert selected["book", ex.uid, "bm25"]["starts"] == expected
    tokens, positions, targets = pack(tuple(rows), 4)
    for i, trial in enumerate(rows):
        assert len(trial.prompt_ids) == 7936
        assert 7 not in trial.prompt_ids
        np.testing.assert_array_equal(tokens[i, 4096:7936], [2] * 3584 + [3] * 256)
        np.testing.assert_array_equal(positions[i, :4], [7935, 7936, 7937, 0])
        np.testing.assert_array_equal(targets[i, :4], [4, 4, 4, 0])
        np.testing.assert_array_equal(tokens[i, 7936:7939], [4, 4, 0])
    assert not tokens[3].any()
    for other in (replace(ex, target="yyyy"), _example("book", recent="x")):
        _, _, updated = trials(tokenizer, [other])
        for key in selected:
            assert updated[key]["starts"] == selected[key]["starts"]
    _, _, changed = trials(tokenizer, [_example("book", query="a")])
    assert changed["book", ex.uid, "bm25"]["starts"] != expected


@pytest.fixture
def scored(tmp_path, tokenizer):
    examples = [_example("book"), _example("code", target="ééé")]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, examples)
    metadata = dict(checkpoint="tiny", size="mini", stage="ctx65k", dataset_hash=digest)
    native, extra, selections = trials(tokenizer, examples)
    losses = {"4k": [2, 4, 3], "full": [1, 2, 3], "bm25": [1, 1, 1], "random": [5, 4, 5], "contiguous": [2, 3, 4]}
    rows = []
    for groups in (native, extra):
        for batch in groups.values():
            for trial in batch:
                logps = -math.log(2) * np.array([*losses[trial.condition], 100.0])
                row = _record(trial, logps, None, True)
                row.update(metadata)
                key = trial.example.source, trial.example.uid, trial.condition
                if key in selections:
                    row["retrieval"] = selections[key]
                rows.append(row)
    return tmp_path / "scores", corpus, rows, native, metadata


def _save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))


def test_native_controls_are_reusable_with_exact_targets_and_attention_settings(scored):
    path, _, rows, native, metadata = scored
    _save(path, rows)
    reused = native_rows(str(path), native, metadata)
    assert len(reused) == 4
    assert all(len(row["token_bits"]) == 3 for row in reused)
    with pytest.raises(ValueError, match="mismatched"):
        native_rows(str(path), native, {**metadata, "depth_ramp": 0.25})
    with pytest.raises(ValueError, match="mismatched"):
        native_rows(str(path), native, {**metadata, "checkpoint": "other"})
    rows[0]["token_bits"][0] += 1.0
    _save(path, rows)
    with pytest.raises(ValueError, match="token-losses"):
        native_rows(str(path), native, metadata)


def test_mixture_uses_the_original_two_view_baseline_and_byte_denominators(scored):
    path, corpus, rows, _, _ = scored
    _save(path, rows)
    prior = native_compare(path, corpus, ("4k", "full"))
    two = next(r for r in prior if r.rule == RULE and r.cap == "full" and r.source == "book_code")
    results = {(r.source, r.expert): r for r in compare(path, corpus)}
    bm25 = results["book_code", "bm25"]
    # Both documents have three target tokens, with three and six UTF-8 bytes respectively.
    assert bm25.short.value == pytest.approx((9 / 3 + 9 / 6) / 2)
    assert bm25.expert_alone.value == pytest.approx((3 / 3 + 3 / 6) / 2)
    assert bm25.two_view.value - bm25.native_full.value == pytest.approx(two.delta_loss.value)
    assert bm25.delta_gain_vs_two.low > 0
    assert bm25.delta_gain_vs_two.value == pytest.approx(-bm25.delta_vs_two.value)
    for name, delta in (("random", bm25.delta_vs_random), ("contiguous", bm25.delta_vs_contiguous)):
        assert delta.value == pytest.approx(bm25.three_view.value - results["book_code", name].three_view.value)
        assert delta.high < 0


@pytest.mark.parametrize("error", ["target", "prefix", "missing", "overlap"])
def test_report_rejects_corrupt_or_unpaired_expert_scores(scored, error):
    path, corpus, rows, _, _ = scored
    extra = next(row for row in rows if row["condition"] == "bm25")
    if error == "target":
        extra["target_hash"] = "wrong"
    elif error == "prefix":
        extra["retrieval"]["full_hash"] = "wrong"
    elif error == "missing":
        rows.remove(extra)
    else:
        extra["retrieval"]["starts"][-1] = extra["retrieval"]["prefix_tokens"]
    _save(path, rows)
    with pytest.raises(ValueError, match=r"Target changed|Mismatched histories|Missing matched"):
        compare(path, corpus)
