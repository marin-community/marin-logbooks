# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import random
from collections import Counter
from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq

from . import corpus
from .corpus import encode
from .holdout import Seen
from .long_agents import write_panel
from .project_code import MAX_HISTORY_CHARS, _history, records, select, trim_65k
from .testing_corpus import code_tokenizer


def _record(repo, size, *, commit="initial", completion=None):
    if completion is None:
        completion = "".join(random.Random(repo).choices("abcédefghij\n ", k=3500)) + "FUTURE"
    return {
        "repo": repo,
        "commit_hash": commit,
        "completion_file": {"filename": "src/answer.py", "content": completion},
        "repo_snapshot": {
            "filename": ["z.py", "b.py", "a.py", "src/./answer.py", "dup.py", "./dup.py", "notes.md"],
            "content": ["last", "second", "ab" * size, completion, "DUP1", "DUP2", "NOTES"],
        },
    }


def test_shared_windows_are_nested_at_both_token_budgets_and_end_at_the_same_file_cut():
    marin, qwen = code_tokenizer([("a", "b")]), code_tokenizer([])
    record = _record("owner/main", 265_000)
    [sample], stats = select([record], marin, qwen, Seen())
    assert stats["excluded_file_entries"] == 3
    long = sample.example
    short = trim_65k(long)
    assert (short.uid, short.target) == (long.uid, long.target)
    assert short.prompts == {**{k: long.prompts[k] for k in ("4k", "16k", "32k")}, "full": long.prompts["64k"]}
    prompt = long.prompts["full"]
    before, prefix = prompt.split("# File: src/answer.py\n")
    assert before.endswith("\n\n# File: b.py\nsecond\n\n# File: z.py\nlast\n\n")
    assert not any(marker in prompt for marker in ("DUP1", "DUP2", "NOTES", "FUTURE", long.target))
    assert record["completion_file"]["content"].startswith(prefix + long.target)
    assert 256 <= sample.prefix_tokens == len(encode(marin, prefix)) <= 2048
    assert len(encode(marin, long.target)) == 240
    assert tuple(long.prompts) == ("4k", "16k", "32k", "64k", "128k", "full")
    previous = ""
    for key, text in long.prompts.items():
        assert text.endswith(previous) and len(text) > len(previous)
        previous = text
        limit = 262_144 if key == "full" else int(key[:-1]) * 1024
        for tok in (marin, qwen):
            assert len(encode(tok, text)) + len(encode(tok, long.target)) <= limit


def test_select_prefers_long_support_per_repository_and_excludes_past_targets_and_repositories(tmp_path):
    tok = code_tokenizer([])
    first = _record("org/one", 35_000)
    second = _record("org/two", 35_000)
    extended = _record("Org/One/", 135_000, commit="updated")
    rows = [first, second, extended, _record("org/one", 140_000, commit="last")]
    [a, b], stats = select(rows, tok, tok, Seen())
    assert (a.row_index, b.row_index) == (2, 1)
    assert stats["upgraded"] == stats["already_long"] == 1
    assert "64k" in a.example.prompts and "64k" not in b.example.prompts
    assert trim_65k(b.example) == b.example
    previous = tmp_path / "previous.gz"
    write_panel(previous, [trim_65k(a.example)])
    seen = Seen()
    seen.exclude(previous)
    # Exactly 256 prefix and 240 target characters force the identical target at a new repository.
    clone = _record("org/three", 35_000, completion="p" * 256 + a.example.target)
    [fresh], support = select([first, clone, second], tok, tok, seen)
    assert fresh.example == b.example
    assert support["excluded_repository"] == support["duplicate_target"] == 1


def test_copied_answer_and_insufficient_source_do_not_displace_later_valid_continuations():
    tok = code_tokenizer([])
    copied = _record("repo", 35_000)
    copied["repo_snapshot"]["content"][0] = copied["completion_file"]["content"]
    rows = [
        copied,
        _record("repo", 35_000, completion="x" * 495),
        _record("repo", 200),
        _record("repo", 35_000, completion="z" * 256 + "y" * 240),
        _record("clone", 35_000, completion="q" * 256 + "y" * 240),
    ]
    [sample], stats = select(rows, tok, tok, Seen())
    assert sample.row_index == 3
    assert sample.example.target == "y" * 240
    assert (
        stats["copied_target"] == stats["no_continuation"] == stats["no_shared_window"] == stats["duplicate_target"] == 1
    )


def test_huge_file_only_contributes_the_visible_suffix():
    contents = "a" * (MAX_HISTORY_CHARS + 1)
    history = _history({"filename": ["huge.py"], "content": [contents]}, "b.py", "é", Counter())
    assert history == (contents + "\n\n# File: b.py\né")[-MAX_HISTORY_CHARS:]


def test_smoke_limit_stops_before_opening_another_shard(tmp_path, monkeypatch):
    rows = [_record("a", 30), _record("b", 30)]
    path = tmp_path / "test.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    opened = []

    def local(repo, filename, *, repo_type, revision):
        opened.append(filename)
        return path

    monkeypatch.setattr(corpus, "hf_hub_download", local)
    assert list(islice(records(), 2)) == rows
    assert opened == ["data/huge_context/test-00000-of-00011.parquet"]
    opened.clear()
    assert len(list(records())) == 2 * 17
    assert opened[10] == "data/huge_context/test-00010-of-00011.parquet"
    assert opened[-1] == "data/large_context/test-00005-of-00006.parquet"
