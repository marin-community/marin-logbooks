# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from .corpus import Example, encode
from .holdout import Seen, continuations, select, validation_books
from .long_agents import write_panel


def _tokenizer(merges):
    backend = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2, "é": 3}, merges))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def test_exclude_previous_sources_and_targets_before_selecting_distinct_tasks(tmp_path):
    seen = Seen()
    for source, uid, target in (("lookup", "first", "a"), ("agent", "second", "b")):
        path = tmp_path / f"{source}.gz"
        write_panel(path, [Example(source, uid, {"full": "ab"}, target)])
        seen.exclude(path)

    marin, qwen = _tokenizer([("a", "b")]), _tokenizer([])
    history = "ab" * 16_000
    target = "é" + "ab" * 140
    candidates = [
        ("first", "éab"),
        ("second", "éab"),
        ("copy-a", "a"),
        ("copy-b", "b"),
        ("too-long-for-qwen", "ab" * 300),
        ("third", target),
        ("third", "bb"),
        ("copy", target),
        ("fourth", "éa"),
    ]
    rows = select(
        "agent", ((uid, history, text) for uid, text in candidates), marin, qwen, length=16384, count=2, seen=seen
    )
    assert [(row.uid, row.target) for row in rows] == [("third", target), ("fourth", "éa")]
    for condition, cap in (("4k", 4096), ("8k", 8192), ("full", 16384)):
        prompt = rows[0].prompts[condition]
        assert history.endswith(prompt)
        for tok in (marin, qwen):
            assert tok.decode(encode(tok, prompt), clean_up_tokenization_spaces=False) == prompt
            assert len(encode(tok, prompt)) + len(encode(tok, target)) <= cap
        assert len(encode(qwen, prompt)) + len(encode(qwen, target)) == cap


def test_book_selection_excludes_previous_editions_and_preserves_document_boundaries():
    marin = _tokenizer([])
    text = "abé" * 100
    test = [{"short_book_title": "Old Title"}]
    validation = [
        {"short_book_title": " OLD  title ", "url": "/1", "text": text},
        {"short_book_title": "Used for lookup", "url": "/2", "text": text},
        {"short_book_title": "New Title", "url": "/3", "text": text},
        {"short_book_title": "new title", "url": "/4", "text": text},
    ]
    books = validation_books(test, validation)
    [(uid, prompt, target)] = continuations(books, marin, 1056, Seen(uids={"2"}))
    assert uid == "3"
    assert prompt + target in text
    assert len(encode(marin, prompt)) >= 32
    assert len(encode(marin, target)) == 240
