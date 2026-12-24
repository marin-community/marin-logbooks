# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from . import history_transfer, temporal_mean
from .analysis import Estimate
from .corpus import Example, encode
from .direct_262 import PILOTS
from .long_agents import write_panel
from .measure import grouped_trials, measure, pack, parse_measure_args, read_examples, scoring_trials
from .prefix_swap import _exchange, blocks, paired_blocks, summarize, supplement, write_pairing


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


@pytest.mark.parametrize("contextual", [False, True])
def test_reject_indented_cuts_before_reencoding_and_keep_first_clean_boundary(monkeypatch, contextual):
    # Each byte is a token. In the second decoder an isolated letter ends in
    # whitespace even when the whole prefix up to that letter ends cleanly.
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    if contextual:
        backend.decoder = decoders.Sequence([decoders.ByteLevel(), decoders.Replace(Regex("^[ab]$"), "a ")])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    a, b = "a" + " a" * 89, "b" + " b" * 89
    # The em space before cut 183 spans three tokens. Looking only at the
    # preceding token there gives a replacement character, hiding the space.
    indent = " \u2003" + " " * 116
    words = " b" * 60
    docs = [
        Example("code", name, {"64k": " c", "full": text + " c"}, "cc")
        for name, text in (("a", a + indent), ("b", b + words))
    ]
    full_decodes, full_encodes = [], []
    decode_text, encode_text = tok.decode, tok.encode

    def decode_counted(ids, **kwargs):
        if len(ids) > 32:
            full_decodes.append(len(ids))
        return decode_text(ids, **kwargs)

    def encode_counted(text, **kwargs):
        if len(text) > 32:
            full_encodes.append(len(text))
        return encode_text(text, **kwargs)

    monkeypatch.setattr(tok, "decode", decode_counted)
    monkeypatch.setattr(tok, "encode", encode_counted)
    rows, cut, bridges = _exchange(docs, tok, "64k")
    assert (cut, bridges) == (179, [120, 120])
    assert [row.prompts["swapped"] for row in rows] == [b + indent + " c", a + words + " c"]
    # Both tokenizers only encode the originals and successful exchanges.
    assert len(full_encodes) == 4
    if not contextual:
        # Only the split em space and the chosen cut need whole-prefix checks.
        assert len(full_decodes) <= 10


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


def _wide_examples():
    docs = []
    for c, n in zip("abcdefg", (70, 71, 118, 118, 119, 161, 162), strict=True):
        suffix = " é " + c
        docs.append(Example("code", c, {"64k": suffix, "full": c + (" " + c) * n + suffix}, "éa"))
    return docs


def test_adjacent_pairing_keeps_the_tight_trio_and_is_independent_of_targets_and_tokenizer(tmp_path):
    docs = _wide_examples()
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


class _CopyFirst:
    """Give the exchanged first token half the mass in a vocabulary of 32 symbols."""

    def score(self, tokens, positions, targets):
        return np.log(np.where(targets == tokens[:, :1], 0.5, 0.5 / 31))


@pytest.mark.parametrize("model", ["native", "qwen", "mean", "transfer"])
def test_in_memory_scores_and_digest_match_the_serialized_exchange(tmp_path, monkeypatch, capsys, model):
    monkeypatch.chdir(tmp_path)
    marin = _tokenizer()
    # Merging only these letters would change the donor groups if used for length matching.
    tok = _tokenizer("bfg") if model == "qwen" else marin
    if model == "qwen":
        marin.save_pretrained("marin-community/marin-tokenizer")
    docs = _wide_examples()
    plan, panel = tmp_path / "plan.json", tmp_path / "reference.gz"
    write_pairing(plan, docs, marin, "64k")
    write_panel(panel, supplement(docs, tok, "64k", pairing=plan))
    expected_hash, swapped = read_examples(str(panel), 0, ["code"])
    reference = measure(_CopyFirst(), grouped_trials(tok, swapped, ["swapped"]), 16384)

    flags = "--corpus original --out scores --length-matched-swap --sources code --conditions swapped".split()
    if model == "qwen":
        args = parse_measure_args([*flags, "--stage", "qwen", "--size", "2B"])
    else:
        flags += "--stage ctx262k --size d768".split()
        if model == "native":
            args = parse_measure_args(flags)
        else:
            flags += ["--checkpoint", f"root/grug/{PILOTS['d768']}/2026.12.23/checkpoints/step-11740"]
            flags += "--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .2 1".split()
            if model == "mean":
                args = temporal_mean.parse_args(flags)
            else:
                args = history_transfer.parse_args([*flags, "--anchor", "cut", "--strength", ".5"])
            with pytest.raises(SystemExit):
                temporal_mean.parse_args([*flags, "--history-guard", "0", "--similarity-scale", "16", "--token-losses"])

    before = set(tmp_path.rglob("*"))
    digest, groups = scoring_trials(args, tok, "original", docs[::-1])
    rows = measure(_CopyFirst(), groups, args.batch_tokens)
    assert digest == expected_hash
    assert rows == reference
    assert set(tmp_path.rglob("*")) == before
    logs = capsys.readouterr()
    serialized = json.dumps(rows, ensure_ascii=False) + logs.out + logs.err
    assert all(ex.target not in serialized and ex.prompts["swapped"] not in serialized for ex in swapped)


@pytest.mark.parametrize(
    "options",
    [
        "--stage ctx65k --size d1536",
        "--stage qwen --size 0.8B",
        "--per-source 1",
        "--sources book code",
        "--sources agent",
        "--conditions 64k full swapped",
        "--continuous-cache",
        "--context-scales 0 1",
    ],
)
def test_in_memory_swap_rejects_incompatible_sampling_and_scoring(options):
    base = "--stage ctx262k --size d2048 --corpus original --out scores --sources book --conditions swapped"
    with pytest.raises(SystemExit):
        parse_measure_args([*base.split(), "--length-matched-swap", *options.split()])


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
