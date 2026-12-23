# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from . import long_books
from .corpus import Example, encode
from .holdout import Seen
from .long_agents import write_panel
from .long_books import HISTORY_GRID, panel, training_titles


def _tokenizer(split_accent):
    backend = Tokenizer(models.WordLevel({"book ": 0, "café ": 1, "caf": 2, "é ": 3, "<unk>": 4}, unk_token="<unk>"))
    rule = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    if split_accent:
        rule = pre_tokenizers.Sequence([rule, pre_tokenizers.Split("é", behavior="merged_with_next")])
    backend.pre_tokenizer = rule
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def test_long_title_exclusions_and_shared_target_inclusive_windows():
    # The second vocabulary needs 4% more tokens to encode exactly the same text.
    text = ("book " * 24 + "café ") * 10_455
    previous = [{"url": "/1", "short_book_title": "The Collected Works Volume 2 by A"}]
    candidates = [
        {"url": "/1", "short_book_title": "Other edition", "text": text},
        {"url": "/2", "short_book_title": "Collected Works Vol. 1 by B", "text": text},
        {"url": "/3", "short_book_title": "Previous lookup background", "text": text},
        {"url": "/4", "short_book_title": "Repeated target", "text": "book " * 261_360},
        {"url": "/5", "short_book_title": "A New Title by C", "text": text},
    ]
    marin, qwen = _tokenizer(False), _tokenizer(True)
    seen = Seen(uids={"3"}, targets={"book " * 240})
    (ex,) = panel(previous, candidates, marin, qwen, seen=seen, count=1)
    assert ex.uid == "5"
    assert tuple(ex.prompts) == ("4k", "64k", "full")
    for name, cap in (("4k", 4096), ("64k", 65_536), ("full", 262_144)):
        prompt = ex.prompts[name]
        assert ex.prompts["full"].endswith(prompt)
        assert prompt + ex.target in text
        for tok in (marin, qwen):
            ids = encode(tok, prompt)
            assert len(ids) + len(encode(tok, ex.target)) <= cap
            if name == "full":
                assert len(ids) >= 245_760


def test_replication_excludes_later_shard_siblings_and_preserves_the_full_grid(tmp_path, monkeypatch):
    prior = tmp_path / "prior.jsonl.gz"
    write_panel(prior, [Example("book", "7", {}, "old target")])
    seen = Seen()
    seen.exclude(prior)
    plain = "book " * 261_360
    accented = ("book " * 24 + "café ") * 10_455
    candidates = [
        {"url": "/1", "short_book_title": "The Old Work Vol. I by Other", "text": plain},
        {"url": "/2", "short_book_title": "New Name by EARLIER Author", "text": plain},
        {"url": "/3", "short_book_title": "A Different Work Vol. 1 by New Author", "text": plain},
        {"url": "/4", "short_book_title": "Different Work Part 2", "text": accented},
        {"url": "/5", "short_book_title": "Another by New Author", "text": accented},
        {"url": "/6", "short_book_title": "Duplicate target", "text": plain},
        {"url": "/7/", "short_book_title": "Old Work Volume II by Earlier Author", "text": accented},
        {"url": "/8", "short_book_title": "Independent", "text": accented},
    ]
    for name, rows in (("first", candidates[:4]), ("second", candidates[4:])):
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / name)
    monkeypatch.setattr(long_books, "hf_hub_download", lambda repo, filename, **kwargs: tmp_path / filename)
    marin, qwen = _tokenizer(False), _tokenizer(True)
    examples = panel(
        [],
        candidates,
        marin,
        qwen,
        seen=seen,
        count=2,
        train_titles=training_titles(["first", "second"]),
        caps=HISTORY_GRID,
    )
    assert [ex.uid for ex in examples] == ["3", "8"]
    assert len({ex.target for ex in examples}) == 2
    windows = {"4k": 4096, "16k": 16_384, "32k": 32_768, "64k": 65_536, "128k": 131_072, "full": 262_144}
    for ex, text in zip(examples, (plain, accented), strict=True):
        assert ex.prompts.keys() == windows.keys()
        short = long_books.at_65k(ex)
        assert short.target == ex.target and short.uid == ex.uid
        assert list(short.prompts) == ["4k", "16k", "32k", "full"]
        assert short.prompts["full"] == ex.prompts["64k"]
        assert all(short.prompts[c] == ex.prompts[c] for c in ("4k", "16k", "32k"))
        shorter = ""
        for name, cap in windows.items():
            prompt = ex.prompts[name]
            assert len(prompt) > len(shorter) and prompt.endswith(shorter)
            assert prompt + ex.target in text
            for tok in (marin, qwen):
                ids = encode(tok, prompt) + encode(tok, ex.target)
                assert len(ids) <= cap
                assert tok.decode(ids, clean_up_tokenization_spaces=False) == prompt + ex.target
            shorter = prompt
