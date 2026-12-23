# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from .corpus import encode
from .holdout import Seen
from .long_books import panel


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
    for name, cap in (("4k", 4096), ("64k", 65_536), ("full", 262_144)):
        prompt = ex.prompts[name]
        assert ex.prompts["full"].endswith(prompt)
        assert prompt + ex.target in text
        for tok in (marin, qwen):
            ids = encode(tok, prompt)
            assert len(ids) + len(encode(tok, ex.target)) <= cap
            if name == "full":
                assert len(ids) >= 245_760
