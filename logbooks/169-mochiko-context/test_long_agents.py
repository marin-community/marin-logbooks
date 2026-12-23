# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json

import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from .corpus import Example, encode
from .long_agents import panel, prompt_range, write_panel


def _tokenizer(merges):
    backend = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2, "é": 3}, merges))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def test_agent_split_counts_eligible_unique_tasks_and_shares_prompt_boundaries(tmp_path):
    marin, qwen = _tokenizer([("a", "b")]), _tokenizer([])
    history = "ab" * 66_000
    turns = [
        ("short", "a", "é"),
        ("oversize-for-qwen", history, "ab" * 300),
        ("a", history, "éab"),
        ("a", history, "b"),
        ("b", history, "é"),
    ]
    main = panel(turns, marin, qwen, skip=0, count=1)
    holdout = panel(turns, marin, qwen, skip=1, count=1)
    assert (main[0].uid, holdout[0].uid) == ("a", "b")
    assert main[0].target == "éab"
    assert prompt_range(marin, main) == (32_512, 32_512)
    assert prompt_range(qwen, main) == (65_024, 65_024)
    for condition, window in (("4k", 4096), ("8k", 8192), ("16k", 16384), ("32k", 32768), ("full", 65536)):
        text = main[0].prompts[condition]
        assert history.endswith(text)
        for tok in (marin, qwen):
            assert len(encode(tok, text)) + len(encode(tok, main[0].target)) <= window
    first = tmp_path / "one.gz"
    second = tmp_path / "different-name.gz"
    digest = write_panel(first, main)
    write_panel(second, main)
    assert first.read_bytes() == second.read_bytes()
    data = gzip.decompress(first.read_bytes())
    assert hashlib.sha256(data).hexdigest() == digest
    assert Example(**json.loads(data)) == main[0]
    with pytest.raises(ValueError, match="found only"):
        panel(turns, marin, qwen, skip=1, count=2)
