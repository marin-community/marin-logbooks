# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from . import handoff_mean, temporal_mean
from .adjacent import HISTORY_GRID, adjacent_examples
from .corpus import Example
from .direct_262 import PILOTS
from .matched_continuation import DIRECT_65K
from .measure import measure, pack, parse_args, parse_measure_args, scoring_trials
from .testing_corpus import code_tokenizer


def _document(short: str, source: str = "book", uid: str = "title") -> Example:
    prompts = {cap: "d" * n + short for n, cap in enumerate(HISTORY_GRID)}
    return Example(source, uid, prompts, "unused continuation")


def test_target_is_a_complete_utf8_suffix_within_both_byte_limits():
    # The 4096-byte start is two bytes into a four-byte scalar. The
    # 5-byte start on the shorter document is one byte into a two-byte scalar.
    book = _document("x" * 5000 + "🙂" + "é" * 2047)
    code = _document("abcdéefgh", "code", "repo")
    digest, rows = adjacent_examples([code, book])
    assert [ex.target for ex in rows] == ["é" * 2047, "efgh"]
    for ex, original in zip(rows, [book, code], strict=True):
        assert (ex.source, ex.uid) == (original.source, original.uid)
        assert {k: text + ex.target for k, text in ex.prompts.items()} == original.prompts

    lines = [json.dumps(asdict(ex), ensure_ascii=False, sort_keys=True) + "\n" for ex in rows]
    assert digest == hashlib.sha256("".join(lines).encode()).hexdigest()
    assert adjacent_examples([replace(book, target="other"), code]) == (digest, rows)
    changed = replace(code, prompts={**code.prompts, "full": "additional" + code.prompts["full"]})
    assert adjacent_examples([book, changed])[0] != digest
    _, (exact,) = adjacent_examples([_document("a" * 5000 + "b" * 4096)])
    assert exact.target == "b" * 4096 and exact.prompts["4k"] == "a" * 5000


def test_invalid_documents_are_rejected_even_for_unscored_caps():
    original = _document("abcd")
    for docs in (
        [original, original],
        [_document("abc🙂")],
        [replace(original, source="agent")],
        [replace(original, prompts={k: s for k, s in original.prompts.items() if k != "128k"})],
        [replace(original, prompts={**original.prompts, "32k": "different"})],
        [replace(original, prompts={**original.prompts, "16k": original.prompts["4k"]})],
    ):
        with pytest.raises(ValueError):
            adjacent_examples(docs)


class _RepeatScorer:
    """Give half of the probability mass to the immediately preceding token."""

    def __init__(self, vocab):
        self.vocab = vocab

    def score(self, tokens, positions, targets):
        previous = np.take_along_axis(tokens, positions, axis=1)
        return np.log(np.where(targets == previous, 0.5, 0.5 / (self.vocab - 1)))


def _mean_flags():
    return [
        "--checkpoint",
        f"root/grug/{PILOTS['d768']}/2026.12.23/checkpoints/step-11740",
        *"--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .2 1".split(),
    ]


_COMMON = "--corpus original --out scores --adjacent-target --sources book --conditions 4k 16k 64k full".split()
_NATIVE = "--stage ctx262k --size d768".split()


@pytest.mark.parametrize("worker", ("native", "qwen", "mean", "boost"))
def test_worker_digest_teacher_forcing_and_sanitized_records(worker, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if worker == "qwen":
        args = parse_measure_args([*_COMMON, "--size", "2B", "--stage", "qwen"])
    elif worker == "native":
        args = parse_measure_args([*_COMMON, *_NATIVE])
    elif worker == "mean":
        args = temporal_mean.parse_args([*_COMMON, *_NATIVE, *_mean_flags()])
    else:
        name, step = DIRECT_65K["d768"]
        args = handoff_mean.parse_args(
            [
                *_COMMON,
                *_NATIVE,
                *_mean_flags(),
                "--scope",
                "boost-global",
                "--parent-checkpoint",
                f"root/{name}/2026.12.23/checkpoints/step-{step}",
            ]
        )

    # Tokenization changes the target width across a projection bucket boundary.
    merged = worker == "qwen"
    tok = code_tokenizer([("a", "b")] if merged else [])
    document = _document("c" * 1600 + "ab" * 800)
    expected_hash, (expected,) = adjacent_examples([document])
    digest, groups = scoring_trials(args, tok, "original", [document])
    assert digest == expected_hash
    n = 800 if merged else 1600
    for trials in groups.values():
        tokens, positions, targets = pack(tuple(trials), len(trials))
        for i, trial in enumerate(trials):
            start = len(trial.prompt_ids)
            np.testing.assert_array_equal(positions[i, :n], np.arange(start - 1, start + n - 1))
            np.testing.assert_array_equal(tokens[i, start : start + n - 1], targets[i, : n - 1])
            assert tok.decode(tokens[i, :start]) == expected.prompts[trial.condition]
            assert tok.decode(targets[i, :n]) == expected.target

    rows = measure(_RepeatScorer(len(tok)), groups, args.batch_tokens)
    assert sorted(row["condition"] for row in rows) == sorted(args.conditions)
    for row in rows:
        assert row["n_tokens"] == n and row["n_bytes"] == 1600
        mismatch = np.log2(2 * (len(tok) - 1))
        assert row["bits"] == pytest.approx(mismatch + n - 1 if merged else n * mismatch)
        assert row["target_hash"] == hashlib.sha256(expected.target.encode()).hexdigest()
        assert row["prompt_hash"] == hashlib.sha256(expected.prompts[row["condition"]].encode()).hexdigest()
    logs = capsys.readouterr()
    serialized = json.dumps(rows) + logs.out + logs.err
    assert not list(tmp_path.iterdir())
    for text in (expected.target, expected.prompts["4k"], document.target):
        assert text not in serialized


def test_only_verified_grid_views_and_workers_can_score_adjacent_targets():
    for extra in (
        "--stage ctx65k",
        "--sources agent",
        "--conditions 4k swapped",
        "--continuous-cache",
        "--conditions 4k full --context-scales 0 1",
        "--length-matched-swap --conditions swapped",
    ):
        with pytest.raises(SystemExit):
            parse_measure_args([*_COMMON, *_NATIVE, *extra.split()])
    with pytest.raises(SystemExit):
        parse_args([*_COMMON, *_NATIVE])
    with pytest.raises(SystemExit):
        temporal_mean.parse_args(
            [
                *_COMMON,
                *_NATIVE,
                *_mean_flags(),
                "--history-guard",
                "0",
                "--similarity-scale",
                "16",
                "--token-losses",
            ]
        )
    args = parse_measure_args([*_COMMON, *_NATIVE])
    tok = code_tokenizer([])
    with pytest.raises(ValueError, match="4k token budget"):
        scoring_trials(args, tok, "original", [_document("a" * 4097)])
    with pytest.raises(ValueError, match="Non-reversible target"):
        scoring_trials(args, tok, "original", [_document("a" * 32 + "🙂")])
