# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import string
from collections import Counter
from dataclasses import replace
from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from . import corpus
from .corpus import Example, encode
from .long_agents import write_panel
from .measure import read_examples
from .mrcr import CONDITIONS, NEEDLES, supplement
from .mrcr_replication import _balanced, _Candidate, panel


def _tokenizer(merges):
    vocab = {symbol: i for i, symbol in enumerate([*string.printable, "é", "ab", "cd", "abab", "cdcd"])}
    backend = Tokenizer(models.BPE(vocab, merges))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _row(marin, needles, name, distance, pair="ab", *, prompt_tokens=None):
    messages = [{"role": "user", "content": "Read the conversation."}]

    def turn(request, reply):
        messages.extend([{"role": "user", "content": request}, {"role": "assistant", "content": reply}])

    turn("opening", f"{name} " + (pair * (50_000 - distance) if prompt_tokens is None else ""))
    for index in range(needles):
        turn("repeat this", f"réply {name} {index}\nUser: embedded text")
    turn("ending", f"{name} ")
    messages.append({"role": "user", "content": "Copy the first answer."})
    nonce = f"nonce-{name}"
    suffix = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages[5:]) + "Assistant: " + nonce
    messages[-2]["content"] += pair * (distance - len(encode(marin, suffix)))
    if prompt_tokens is not None:
        full = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages) + "Assistant: " + nonce
        messages[2]["content"] += pair * (prompt_tokens - len(encode(marin, full)))
    prompt = json.dumps(messages)
    return dict(
        prompt=prompt,
        answer=nonce + messages[4]["content"],
        random_string_to_prepend=nonce,
        n_needles=needles,
        desired_msg_index=3,
        n_chars=len(prompt),
    )


def _local_shards(monkeypatch, tmp_path):
    def local_shard(repo, filename, *, repo_type, revision):
        assert (repo, repo_type, revision) == ("openai/mrcr", "dataset", corpus.MRCR)
        return str(tmp_path / filename)

    monkeypatch.setattr(corpus, "hf_hub_download", local_shard)


def test_replication_filters_prior_panels_and_qwen_overflow_and_preserves_exact_official_controls(tmp_path, monkeypatch):
    _local_shards(monkeypatch, tmp_path)
    marin = _tokenizer([("a", "b"), ("c", "d")])
    qwen = _tokenizer([("a", "b")])
    for n, distance in zip(NEEDLES, (4096, 16_384, 32_768), strict=True):
        for shard in (1, 0):
            rows = [_row(marin, n, f"fresh{n}", distance)]
            if n == 2 and shard == 1:
                rows = [_row(marin, 2, name, 8192) for name in ("uid", "prompt", "target")]
                rows.append(_row(marin, 2, "too-wide", 8192, pair="cd"))
            path = tmp_path / f"{n}needle/{n}needle_{shard}.parquet"
            path.parent.mkdir(exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), path)

    uid, prompt, target = islice(corpus.retrieval(marin, 65_536, 3), 3)
    prior = [
        replace(uid, prompts={"full": "different"}, target="different"),
        replace(prompt, uid="2-0-77", target="other"),
        replace(target, uid="2-0-78", prompts={"full": "other"}),
    ]
    path = tmp_path / "prior.jsonl.gz"
    write_panel(path, prior)
    _, excluded = read_examples(str(path), 0, ["mrcr"])
    examples, support = panel(marin, qwen, exclude=excluded, per_stratum=1)
    assert support.excluded_by_reason == {"uid": 1, "full_prompt": 1, "target": 1, "qwen_context": 1}
    assert {k: v for k, v in support.selected.items() if v} == {"2/4096": 1, "4/16384": 1, "8/32768": 1}
    assert len(examples) == 3
    assert supplement(examples) == examples
    for ex in examples:
        assert tuple(ex.prompts) == CONDITIONS
        assert ex.target == f"réply fresh{ex.needles} 0\nUser: embedded text"
        assert ex.prompts["full"].endswith(ex.prompts["4k"])
        assert all(text.endswith(f"Assistant: nonce-fresh{ex.needles}") for text in ex.prompts.values())
        assert 32_768 < len(encode(marin, ex.prompts["full"])) + len(encode(marin, ex.target)) <= 65_536
        assert all(len(encode(qwen, p)) + len(encode(qwen, ex.target)) <= 65_536 for p in ex.prompts.values())


def test_262k_screen_uses_full_prompt_floor_and_separate_answer_budget_in_both_tokenizers(tmp_path, monkeypatch):
    _local_shards(monkeypatch, tmp_path)
    merges = [("a", "b"), ("c", "d"), ("ab", "ab")]
    marin = _tokenizer([*merges, ("cd", "cd")])
    qwen = _tokenizer(merges)
    answer = "réply edge 0\nUser: embedded text"
    rows = {
        2: [
            _row(marin, 2, "floor", 4096, "abab", prompt_tokens=131_072),
            _row(marin, 2, "below", 4096, "abab", prompt_tokens=131_071),
            _row(marin, 2, "wide", 4096, "cdcd", prompt_tokens=150_000),
        ],
        4: [_row(marin, 4, "middle", 65_536, "abab", prompt_tokens=150_000)],
        8: [_row(marin, 8, "edge", 131_072, "abab", prompt_tokens=262_144 - len(encode(marin, answer)))],
    }
    for n, examples in rows.items():
        directory = tmp_path / f"{n}needle"
        directory.mkdir()
        table = pa.Table.from_pylist(examples)
        pq.write_table(table, directory / f"{n}needle_1.parquet")
        pq.write_table(table.slice(0, 0), directory / f"{n}needle_0.parquet")
    prior = Example("mrcr", "2-0-99", {"full": "earlier conversation"}, "earlier target")
    chosen, support = panel(marin, qwen, exclude=[prior], length=262_144)
    assert support.per_stratum == 12
    assert support.excluded_by_reason == {"marin_prompt_too_short": 1, "qwen_context": 1}
    assert {k: v for k, v in support.selected.items() if v} == {"2/4096": 1, "4/65536": 1, "8/131072": 1}
    assert support.marin_full_width[1] == support.qwen_full_width[1] == 262_144
    assert supplement(chosen) == chosen
    assert {ex.needles: ex.distance for ex in chosen} == {2: 4096, 4: 65_536, 8: 131_072}
    for ex in chosen:
        assert tuple(ex.prompts) == CONDITIONS
        assert len(encode(marin, ex.prompts["full"])) >= 131_072
        assert ex.target in ex.prompts["oracle"] and ex.target not in ex.prompts["remove_needle"]


def test_sparse_bins_redistribute_within_needle_count_and_shared_turns_lose_ties():
    def candidate(n, distance, tag):
        uid = f"{n}-0-{tag}"
        ex = Example("mrcr", uid, {"full": f"history {uid}"}, f"answer {uid}", distance, n)
        return _Candidate(ex, distance, frozenset([uid.encode()]), 50_000, 51_000)

    pool = [candidate(n, start, i) for n in (2, 4) for i, start in enumerate((4096, 16_384, 32_768))]
    pool.extend(candidate(8, start, i) for i, start in enumerate((16_384, 32_768, 32_768)))
    # This fourth 4-needle option repeats an assistant turn from every 2-needle option.
    overlaps = frozenset(c.example.uid.encode() for c in pool[:3])
    pool.append(replace(candidate(4, 4096, 4), responses=overlaps))
    selected = _balanced(pool, per_needle_count=3)
    assert selected == _balanced(list(reversed(pool)), per_needle_count=3)
    assert Counter(c.example.needles for c in selected) == {2: 3, 4: 3, 8: 3}
    assert Counter(c.bin_start for c in selected if c.example.needles == 8) == {16_384: 1, 32_768: 2}
    assert "4-0-4" not in {c.example.uid for c in selected}
    # Reusing a target across shards cannot fill a missing seat. Return complete balanced rounds only.
    pool[8] = replace(pool[8], example=replace(pool[8].example, target=pool[7].example.target))
    smaller = _balanced(pool, per_needle_count=3)
    assert Counter(c.example.needles for c in smaller) == {2: 2, 4: 2, 8: 2}
    assert len({c.example.target for c in smaller}) == 6
