# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
from typing import NotRequired, TypedDict

import pytest

from .analysis import Estimate, read_scores, summarize
from .logit_scale import report


class _ScoreRow(TypedDict):
    source: str
    uid: str
    condition: str
    bits: float
    n_bytes: int
    n_tokens: int
    target_hash: str
    prompt_hash: str
    dataset_hash: str
    distance: int | None
    needles: int | None
    greedy_exact: bool | None
    checkpoint: str
    context_scale_bits: NotRequired[list[list[float]]]


def _scores(source, uid, target, losses, *, distance=None) -> list[_ScoreRow]:
    return [
        _ScoreRow(
            source=source,
            uid=uid,
            condition=condition,
            bits=bits,
            n_bytes=len(target.encode()),
            n_tokens=len(target),
            target_hash=hashlib.sha256(target.encode()).hexdigest(),
            prompt_hash=hashlib.sha256(condition.encode()).hexdigest(),
            dataset_hash="dataset",
            distance=distance,
            needles=4 if distance else None,
            greedy_exact=condition == "full" if source == "lookup" else None,
            checkpoint="candidate",
        )
        for condition, bits in losses.items()
    ]


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_paired_bootstrap_preserves_model_offsets_and_equal_domain_weights(tmp_path):
    rows = [
        *_scores("book", "a", "a", {"4k": 4, "full": 1}),
        *_scores("book", "b", "éa", {"4k": 6, "full": 9}),
        *_scores("agent", "a", "Z", {"4k": 3, "full": 2}),
        *_scores("code", "a", "z" * 100, {"4k": 100, "full": 50}),
    ]
    candidate = _write(tmp_path / "mochiko", rows)
    reference = _write(
        tmp_path / "qwen",
        [
            dict(
                row,
                n_tokens=1,
                checkpoint="reference",
                bits=row["bits"] + row["n_bytes"] * (0.5 if row["condition"] == "4k" else 0.25),
            )
            for row in reversed(rows)
        ],
    )
    by_source = {(r.source, r.weighting): r for r in summarize(candidate, reference, resamples=500)}
    book = by_source["book", "micro"]
    assert book.short_bpb.value == book.full_bpb.value == 2.5
    assert book.gain == Estimate(0, -1, 3)
    assert by_source["book", "macro"].gain.value == 1
    assert book.delta_short_bpb == Estimate(-0.5, -0.5, -0.5)
    assert book.delta_full_bpb == Estimate(-0.25, -0.25, -0.25)
    assert book.delta_gain == Estimate(-0.25, -0.25, -0.25)
    natural = by_source["natural", "micro"]
    assert natural.gain.value == pytest.approx(0.5)
    assert natural.gain.low == pytest.approx(1 / 6)
    assert natural.gain.high == pytest.approx(1.5)
    assert natural.delta_gain.value == pytest.approx(-0.25)
    assert by_source["natural", "macro"].gain.value == pytest.approx(5 / 6)


def test_controls_and_optional_windows_use_their_own_paired_documents(tmp_path):
    rows = [
        *_scores("mrcr", "a", "A", {"4k": 2, "query": 4, "full": 1}, distance=8191),
        *_scores("mrcr", "b", "B", {"4k": 5, "8k": 4, "query": 7, "full": 3}, distance=8192),
        *_scores("lookup", "a", "1", {"4k": 5, "decoy": 3, "full": 1}, distance=4800),
    ]
    candidate = _write(tmp_path / "full", rows)
    by_group = {(r.condition, r.distance_bin): r for r in summarize(candidate, distance=True) if r.source == "mrcr"}
    assert by_group["4k", None].gain.value == 1.5
    assert by_group["query", 4096].gain.value == 3
    assert by_group["query", 8192].gain.value == 4
    assert by_group["8k", None].full_bpb.value == 3
    decoy = next(r for r in summarize(candidate) if r.condition == "decoy")
    assert (decoy.short_exact, decoy.full_exact, decoy.gain.value) == (0, 1, 2)
    pilot = _write(tmp_path / "pilot", [r for r in rows if r["condition"] in ("4k", "full")])
    with pytest.raises(ValueError, match="Score sets differ"):
        summarize(candidate, pilot)
    assert all(r.delta_gain == Estimate(0, 0, 0) for r in summarize(candidate, pilot, conditions=["4k"]))
    selected = summarize(candidate, pilot, conditions=["4k"], sources=["mrcr"])
    assert [(r.source, r.gain.value) for r in selected] == [("mrcr", 1.5), ("mrcr", 1.5)]


def test_missing_duplicate_and_nonfinite_rows_cannot_enter_estimates(tmp_path):
    pair = _scores("book", "a", "A", {"4k": 1, "full": 2})
    for rows in (
        pair[:1],
        pair * 2,
        [pair[0], dict(pair[1], bits=float("nan"))],
        [pair[0], dict(pair[1], n_tokens=2)],
        [pair[0], dict(pair[1], qk=1.6)],
    ):
        with pytest.raises(ValueError):
            read_scores(_write(tmp_path / "bad", rows))


@pytest.mark.parametrize("field", ["target_hash", "prompt_hash", "dataset_hash"])
def test_unpaired_cross_model_inputs_are_rejected(tmp_path, field):
    pair = _scores("book", "a", "A", {"4k": 1, "full": 2})
    ref = [dict(row, **{field: "changed"}) for row in pair]
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        summarize(_write(tmp_path / "candidate", pair), _write(tmp_path / "ref", ref))


def test_corpus_detects_a_wholly_missing_document(tmp_path):
    data = b"".join(
        (
            json.dumps(
                dict(
                    source="book", uid=uid, target="A", prompts={"4k": "4k", "full": "full"}, distance=None, needles=None
                )
            )
            + "\n"
        ).encode()
        for uid in ("a", "b")
    )
    corpus = tmp_path / "corpus.jsonl.gz"
    corpus.write_bytes(gzip.compress(data))
    pair = _scores("book", "a", "A", {"4k": 1, "full": 2})
    path = _write(tmp_path / "partial", [dict(row, dataset_hash=hashlib.sha256(data).hexdigest()) for row in pair])
    with pytest.raises(ValueError, match="missing score"):
        summarize(path, corpus=corpus)
    assert summarize(path, corpus=corpus, per_source=1)[0].gain.value == -1


def test_logit_adjustment_uses_the_same_bytes_and_unmodified_baseline(tmp_path):
    corpus = tmp_path / "panel.jsonl.gz"
    examples = [
        dict(source="book", uid=uid, target=target, prompts={"4k": "4k", "full": "full"}, distance=None, needles=None)
        for uid, target in (("a", "a"), ("b", "éa"))
    ]
    data = "".join(json.dumps(ex) + "\n" for ex in examples).encode()
    corpus.write_bytes(gzip.compress(data))
    rows = []
    for ex, (a, b, c) in zip(examples, [(4.0, 1.0, 0.5), (6.0, 9.0, 4.5)], strict=True):
        left, right = _scores("book", ex["uid"], ex["target"], {"4k": a, "full": b})
        left["dataset_hash"] = right["dataset_hash"] = hashlib.sha256(data).hexdigest()
        right["context_scale_bits"] = [[1, b], [0, a], [1.2, c]]
        rows.extend([left, right])
    adjustments = report(_write(tmp_path / "scores", rows), corpus, ("book",))
    assert [r.extra_gain.value for r in adjustments] == pytest.approx([0, 0, 1.25])
    assert adjustments[1].extra_gain == Estimate(0, 0, 0)
    assert adjustments[-1].extra_gain.low == pytest.approx(0.5)
    rows[-1]["context_scale_bits"][0][1] = 8.0
    with pytest.raises(ValueError, match="Inconsistent native endpoint"):
        report(_write(tmp_path / "changed", rows), corpus, ("book",))
