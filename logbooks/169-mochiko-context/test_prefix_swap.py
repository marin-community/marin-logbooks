# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from .analysis import Estimate
from .corpus import Example, encode
from .long_agents import write_panel
from .measure import grouped_trials, pack
from .prefix_swap import blocks, paired_blocks, summarize, supplement, write_pairing


def _tokenizer(merged="abcdefg"):
    vocab = {s: i for i, s in enumerate([" ", "é", *"abcdefg", *(" " + c for c in merged)])}
    backend = Tokenizer(models.BPE(vocab, [(" ", c) for c in merged]))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _examples(source, letters, target):
    return [
        Example(source, c, {"4k": " é " + c, "full": c + (" " + c) * (80 + i) + " é " + c}, target)
        for i, c in enumerate(letters)
    ]


def test_each_peer_prefix_is_exchanged_once_with_a_clean_unchanged_bridge():
    tok = _tokenizer()
    original = _examples("book", "abc", "éa") + _examples("code", "cd", "é")
    rows = supplement(original, tok)
    assert rows == supplement(original[::-1], tok)
    for group in blocks(rows):
        for i, row in enumerate(group):
            # One initial letter plus 80 merged tokens precede the shortest recent suffix.
            cut = 81 - 16
            full = encode(tok, row.prompts["full"])
            peer = encode(tok, group[i - 1].prompts["full"])
            swapped = encode(tok, row.prompts["swapped"])
            assert swapped == peer[:cut] + full[cut:]
            assert row.prompts["swapped"].endswith(row.prompts["4k"])
            assert row.prompts["swapped"] != row.prompts["full"]
            (trials,) = grouped_trials(tok, [row], ["full", "swapped"]).values()
            _, positions, targets = pack(tuple(trials), 2)
            np.testing.assert_array_equal(positions[0], positions[1])
            np.testing.assert_array_equal(targets[0], targets[1])
            assert targets[0, 0] == encode(tok, "é")[0]
    with pytest.raises(ValueError, match="non-reversible"):
        supplement([replace(row, target="éλ") for row in original], tok)


def _scores(tmp_path, examples, digest, improvement, recent="4k", pairing=None):
    paths = []
    tok = _tokenizer()
    for conditions in ((recent, "full"), ("swapped",)):
        path = tmp_path / f"{conditions[0]}-{improvement}.jsonl"
        with path.open("w") as output:
            for group in paired_blocks(examples, recent, pairing):
                for i, ex in enumerate(group):
                    size = len(ex.target.encode())
                    short = {"book": 2, "code": 4, "agent": 6}[ex.source]
                    # The opposite one-bit changes cancel only when the pair is resampled intact.
                    bits = {
                        recent: short * size,
                        "full": (short - 1 - improvement) * size,
                        "swapped": (short + 1 - improvement / 2) * size + (-1) ** i,
                    }
                    for name in conditions:
                        row = dict(
                            checkpoint=f"step-{improvement}",
                            size="d512",
                            stage="ctx16k",
                            source=ex.source,
                            uid=ex.uid,
                            condition=name,
                            dataset_hash=digest if name == "swapped" else "original",
                            prompt_hash=hashlib.sha256(ex.prompts[name].encode()).hexdigest(),
                            target_hash=hashlib.sha256(ex.target.encode()).hexdigest(),
                            prompt_tokens=len(encode(tok, ex.prompts[name])),
                            n_bytes=size,
                            n_tokens=len(encode(tok, ex.target)),
                            bits=bits[name],
                        )
                        output.write(json.dumps(row) + "\n")
        paths.append(path)
    return tuple(paths)


def test_paired_exchange_resampling_and_strict_score_matching(tmp_path):
    docs = _examples("book", "abcd", "é") + _examples("agent", "abcd", "a") + _examples("code", "abcd", "éé")
    examples = supplement(docs, _tokenizer())
    panel = tmp_path / "panel.gz"
    digest = write_panel(panel, examples)
    before, after = [_scores(tmp_path, examples, digest, x) for x in (0, 0.5)]
    result = summarize(panel, [before, after])
    first, last = [row for row in result if row.source == "natural"]
    assert (first.documents, first.blocks) == (12, 6)
    assert first.bpb["short"] == Estimate(4, 4, 4)
    assert first.bpb["benefit"] == Estimate(2, 2, 2)
    assert last.delta_from_first is not None
    assert last.delta_from_first["benefit"] == Estimate(0.25, 0.25, 0.25)
    assert last.delta_from_first["distractor_cost"] == Estimate(-0.25, -0.25, -0.25)
    assert last.delta_from_first["gain"] == Estimate(0.5, 0.5, 0.5)
    swaps = after[1]
    rows = [json.loads(line) for line in swaps.read_text().splitlines()]
    for field, change, reason in (
        ("prompt_tokens", 42, "Unequal long contexts"),
        ("n_tokens", 99, "Target tokenization"),
        ("target_hash", "mismatch", "Prompt or target"),
        ("qk", 10, "Mixed checkpoint"),
        ("tokenizer_revision", "different", "tokenizer revision"),
        ("tail_slope", 0.0, "Mixed checkpoint"),
        ("kv_handoff", {"heads": 8}, "Mixed checkpoint"),
    ):
        bad = [dict(rows[0], **{field: change}), *rows[1:]]
        swaps.write_text("".join(json.dumps(row) + "\n" for row in bad))
        with pytest.raises(ValueError, match=reason):
            summarize(panel, [after])


@pytest.mark.parametrize("cap", ["16k", "64k"])
def test_marginal_exchange_preserves_the_entire_intermediate_suffix(tmp_path, cap):
    tok = _tokenizer()
    # Books have twice the target bytes. Each domain must still receive half the weight.
    docs = _examples("book", "ab", "é") + _examples("code", "cd", "a")
    rows = []
    for ex in docs:
        suffix = (" " + ex.uid) * (65_520 if cap == "64k" else 30) + ex.prompts["4k"]
        rows.append(replace(ex, prompts={"4k": ex.prompts["4k"], cap: suffix, "full": ex.prompts["full"] + suffix}))
    base = supplement(rows, tok)
    samples = supplement(rows, tok, cap)
    for short, long in zip(base, samples, strict=True):
        assert not short.prompts["swapped"].endswith(long.prompts[cap])
        assert long.prompts["swapped"].endswith(long.prompts[cap])
        assert long.prompts["swapped"] != long.prompts["full"]
        (trials,) = grouped_trials(tok, [long], ["full", "swapped"]).values()
        tokens, positions, targets = pack(tuple(trials), 2)
        recent = len(encode(tok, long.prompts[cap]))
        end = len(trials[0].prompt_ids)
        np.testing.assert_array_equal(tokens[0, end - recent : end], tokens[1, end - recent : end])
        np.testing.assert_array_equal(positions[0], positions[1])
        np.testing.assert_array_equal(targets[0], targets[1])
    panel = tmp_path / "panel.gz"
    digest = write_panel(panel, samples)
    scores = _scores(tmp_path, samples, digest, 0.5, cap)
    result = summarize(panel, [scores], cap)
    book, code, combined = result
    assert [book.source, code.source, combined.source] == ["book", "code", "book_code"]
    assert book.bpb["short"] == Estimate(2, 2, 2)
    assert code.bpb["short"] == Estimate(4, 4, 4)
    # With no agents the equal-domain short loss is (2 + 4) / 2.
    assert combined.bpb["short"] == Estimate(3, 3, 3)
    assert combined.bpb["full"] == Estimate(1.5, 1.5, 1.5)
    assert combined.bpb["gain"] == Estimate(1.5, 1.5, 1.5)


def test_adjacent_pairing_keeps_the_tight_trio_and_is_independent_of_targets_and_tokenizer(tmp_path):
    docs = []
    for c, n in zip("abcdefg", (70, 71, 118, 118, 119, 161, 162), strict=True):
        suffix = " é " + c
        docs.append(Example("code", c, {"64k": suffix, "full": c + (" " + c) * n + suffix}, "éa"))
    marin, other = _tokenizer(), _tokenizer("a")
    path, replay = tmp_path / "plan.json", tmp_path / "replay.json"
    write_pairing(path, docs, marin, "64k")
    write_pairing(replay, [replace(ex, target="changed") for ex in reversed(docs)], marin, "64k")
    assert path.read_bytes() == replay.read_bytes()
    with pytest.raises(FileExistsError):
        write_pairing(path, docs, marin, "64k")
    with pytest.raises(ValueError, match="different recent cap"):
        paired_blocks(docs, "4k", path)
    groups = paired_blocks(docs, "64k", path)
    assert [{x.uid for x in group} for group in groups] == [set("ab"), set("cde"), set("fg")]
    for tok in (marin, other):
        rows = supplement(docs[::-1], tok, "64k", pairing=path)
        for group in paired_blocks(rows, "64k", path):
            for i, ex in enumerate(group):
                swapped = ex.prompts["swapped"]
                assert swapped.startswith(group[i - 1].uid) and swapped.endswith(ex.prompts["64k"])
                assert len(encode(tok, swapped)) == len(encode(tok, ex.prompts["full"]))
                assert ex.target == "éa"
    changed = replace(docs[0], prompts={**docs[0].prompts, "full": "x" + docs[0].prompts["full"]})
    with pytest.raises(ValueError, match="prompt digest"):
        paired_blocks([changed, *docs[1:]], "64k", path)
    plan = json.loads(path.read_text())
    plan["blocks"][1].reverse()
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="order"):
        paired_blocks(docs, "64k", path)


def test_length_pair_bootstrap_validates_recorded_native_lengths_and_exchange_cycles(tmp_path):
    docs = _examples("code", "abcdef", "é")
    plan, panel = tmp_path / "plan.json", tmp_path / "panel.gz"
    write_pairing(plan, docs, _tokenizer(), "4k")
    rows = supplement(docs, _tokenizer(), pairing=plan)
    digest = write_panel(panel, rows)
    pair = _scores(tmp_path, rows, digest, 0, pairing=plan)
    (report,) = summarize(panel, [pair], pairing=plan)
    assert report.bpb["benefit"] == Estimate(2, 2, 2)
    with pytest.raises(ValueError, match=r"rotation|conserve"):
        summarize(panel, [pair])
    bad = [json.loads(line) for line in pair[0].read_text().splitlines()]
    next(r for r in bad if r["condition"] == "4k")["prompt_tokens"] += 1
    pair[0].write_text("".join(json.dumps(r) + "\n" for r in bad))
    with pytest.raises(ValueError, match="native prompt token counts"):
        summarize(panel, [pair], pairing=plan)
