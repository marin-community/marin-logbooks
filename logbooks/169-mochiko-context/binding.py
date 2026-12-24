# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Counterfactual word bindings and CPU support audit on direct 262K rows.

Choose *all* edits from the first 64 Ki tokens of a packed document alone.
Exchange equal-count words in that prefix. The native LM input stays intact.
Retrospectively score the first return of either word, with no recent mention
and no exact four-token template for that choice. A predictor at i scores i+1.

Run with --size d1024 --updates 8 or 64 and --corpus followed by the seven
standard evaluation panels. Only counts, aggregates and digests leave the job.
"""

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass, field, replace
from itertools import islice

import jax
import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .chunk_boundary import PERIODIC_BATCH as BATCH
from .displacement import SEPARATORS
from .pool_audit import ANCHOR, Anchors, Exposure, panel_anchors
from .relabel import word_classes
from .repeat_audit import UPDATES, RowStream, _pilot, _rows, _segments
from .tail import _predictor_ranges
from .tile_audit import _domain
from .train import DIRECT_65K, EVIDENCE_AUDIT_SEED, EVIDENCE_SEEDS, PUBLISHED_PREFIX, SAMPLE

LENGTH = 262_144
PREFIX = GAP = 65_536
CUE = 4
CAP = 128
FREQUENCY = (2, 8)
BOUNDARIES = SEPARATORS.replace("_", "")
SEED = b"binding169-v1"
RECIPE = (SEED.decode(), PREFIX, GAP, CUE, CAP, FREQUENCY, BOUNDARIES)
MIN_DECISIONS = 2048
MIN_FRAGMENTS = 32


@dataclass(frozen=True)
class Vocabulary:
    kind: np.ndarray
    spelling: np.ndarray
    starts_boundary: np.ndarray
    ends_boundary: np.ndarray
    special: np.ndarray


def vocabulary(vocab: dict[str, int], special_ids: Sequence[int]) -> Vocabulary:
    """Classify entire ASCII words, grouping bare and space-prefixed BPE spellings."""
    kind = word_classes(vocab, special_ids)
    spelling = np.arange(len(kind), dtype=np.int32)
    starts, ends, special = (np.zeros_like(kind, dtype=bool) for _ in range(3))
    special[list(special_ids)] = True
    for text, index in vocab.items():
        if not text or special[index]:
            continue
        starts[index] = text[0] in BOUNDARIES
        ends[index] = text[-1] in BOUNDARIES
        if 4 <= kind[index] <= 6:
            spelling[index] = vocab.get(text[1:], index)
    return Vocabulary(kind, spelling, starts, ends, special)


@dataclass(frozen=True)
class Plan:
    """Counterfactual tokens and unpadded arrays of predictor positions and foil token IDs."""

    tokens: np.ndarray
    positions: np.ndarray
    alternatives: np.ndarray
    counts: Counter[str]


def _whole(tokens: np.ndarray, v: Vocabulary) -> np.ndarray:
    """Check both word boundaries inside the supplied slice, including the prefix cut."""
    kind = v.kind[tokens]
    whole = (kind > 0) & (kind <= 6)
    whole[1:] &= ((kind[1:] >= 4) | v.ends_boundary[tokens[:-1]]) & ~v.special[tokens[:-1]]
    whole[:-1] &= v.starts_boundary[tokens[1:]]
    whole[[0, -1]] = False
    return whole


def _pairs(tokens: np.ndarray, weights: np.ndarray, v: Vocabulary, counts: Counter[str]) -> np.ndarray:
    # Both members must occur only as complete words in the prefix, with
    # identical counts even after merging alternative leading-space spellings.
    freq = np.bincount(tokens, minlength=len(v.kind))
    eligible = (v.kind > 0) & (v.kind <= 6) & (freq >= FREQUENCY[0]) & (freq <= FREQUENCY[1])
    counts["frequency_types"] = int(eligible.sum())
    whole = _whole(tokens, v)
    whole[1:] &= weights[:-1] > 0
    eligible[tokens[~whole]] = False
    counts["whole_types"] = int(eligible.sum())
    aliases = np.bincount(v.spelling[tokens], minlength=len(freq))
    ids = np.flatnonzero(eligible & (aliases[v.spelling] == freq))
    counts["single_spelling_types"] = len(ids)
    seed = hashlib.blake2b(tokens, digest_size=8, person=SEED).digest()
    np.random.default_rng(int.from_bytes(seed, "little")).shuffle(ids)
    group = v.kind[ids] * (FREQUENCY[1] + 1) + freq[ids]
    ordered = np.argsort(group, kind="stable")
    buckets = np.split(ids[ordered], np.flatnonzero(np.diff(group[ordered])) + 1)
    return np.concatenate([bucket[: len(bucket) // 2 * 2].reshape(-1, 2) for bucket in buckets])


def plan(row: GrugLmExample, v: Vocabulary) -> Plan:
    """Construct a second view independently of subsequent labels or evaluation anchors."""
    x = np.ascontiguousarray(row.tokens, dtype="<i4")
    weights = np.asarray(row.loss_weight)
    if x.shape != (LENGTH,) or weights.shape != x.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Expected a packed 262K row with valid supervision")
    counts = Counter(rows=1, decisions=0, eligible=0, pairs=0, edits=0, overlap_fragments=0)
    starts, stops = _predictor_ranges(row)
    # A 262K row can contain at most one fragment with room for both windows.
    long = np.flatnonzero(stops - starts > PREFIX + GAP)
    empty = np.empty(0, dtype=np.int32)
    if not len(long):
        return Plan(x, empty, empty, counts)
    lo, end = int(starts[long[0]]), int(stops[long[0]]) + 1
    doc, weight = x[lo:end], weights[lo:end]
    if doc.min() < 0 or doc.max() >= len(v.kind):
        raise ValueError("Unknown token in packed document")
    counts["long_fragments"] = 1
    prefix = doc[:PREFIX]
    pairs = _pairs(prefix, weight[:PREFIX], v, counts)
    counts["pairs"] = len(pairs)
    swapped = x.copy()
    mapping = np.arange(len(v.kind), dtype=np.int32)
    mapping[pairs] = pairs[:, ::-1]
    swapped[lo : lo + PREFIX] = mapping[prefix]
    counts["edits"] = int(np.count_nonzero(swapped[lo : lo + PREFIX] != prefix))

    # First occurrence of either spelling of either word. Reject a return
    # inside a larger piece instead of treating a later hit as the first.
    suffix = doc[PREFIX:]
    first = np.full(len(v.kind), len(doc), dtype=np.int32)
    np.minimum.at(first, v.spelling[suffix], np.arange(PREFIX, len(doc), dtype=np.int32))
    q = first[v.spelling[pairs]].min(axis=1)
    counts["returning"] = int(np.count_nonzero(q < len(doc)))
    q = q[(q >= PREFIX + GAP) & (q < len(doc))]
    counts["distant"] = len(q)
    q = q[_whole(doc, v)[q] & (mapping[doc[q]] != doc[q]) & (weight[q - 1] > 0)]
    counts["supervised_whole_returns"] = len(q)

    # Exclude exact continuations in either view, including matches to the
    # wrong partner. The four tokens immediately preceding q are unchanged.
    location = np.full(len(v.kind), -1, dtype=np.int32)
    location[doc[q]] = location[mapping[doc[q]]] = q
    earlier = np.flatnonzero(location[prefix] >= 0)
    earlier = earlier[earlier >= CUE]
    target = location[prefix[earlier]]
    offsets = np.arange(-CUE, 0)
    cues = doc[target[:, None] + offsets]
    indices = earlier[:, None] + offsets
    copied = np.all(prefix[indices] == cues, axis=1) | np.all(mapping[prefix[indices]] == cues, axis=1)
    q = q[~np.isin(q, target[copied])]
    counts["eligible"] = len(q)
    if len(q) > CAP:
        # Subsampling sees the eligible decisions, never changes the prefix.
        rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(prefix, digest_size=8).digest(), "little"))
        q = rng.choice(q, size=CAP, replace=False)
    q.sort()
    counts["decisions"] = len(q)
    counts["title_or_upper"] = int(np.count_nonzero(v.kind[doc[q]] % 3 != 1))
    return Plan(swapped, q + lo - 1, mapping[doc[q]], counts)


@dataclass
class _Support:
    counts: Counter[str] = field(default_factory=Counter)
    fragments: set[bytes] = field(default_factory=set)
    decisions: set[bytes] = field(default_factory=set)

    def summary(self) -> dict:
        return dict(
            **self.counts,
            distinct_fragments=len(self.fragments),
            distinct_decisions=len(self.decisions),
            duplicate_decisions=self.counts["decisions"] - len(self.decisions),
        )


def audit(rows: RowStream, anchors: Anchors, v: Vocabulary) -> dict:
    """Audit both complete streams, including unchanged documents and duplicate queries."""
    total = _Support()
    domains = {"code": _Support(), "noncode": _Support()}
    cells: dict[str, _Support] = defaultdict(_Support)
    streams = {name: hashlib.sha256() for name in ("original", "swapped")}
    exposure = {name: Exposure() for name in streams}
    labels = hashlib.sha256()
    per_batch: list[int] = []
    for index, (name, row) in enumerate(rows):
        selected = plan(row, v)
        x = np.ascontiguousarray(row.tokens, dtype="<i4")
        segments = _segments(row)
        weights = np.ascontiguousarray(row.loss_weight, dtype="<f4")
        counts = selected.counts.copy()
        groups = (total, domains["code" if _domain(name) == "code" else "noncode"], cells[name])
        for key, tokens in (("original", x), ("swapped", selected.tokens)):
            h = streams[key]
            h.update(json.dumps([name, LENGTH]).encode())
            h.update(tokens)
            h.update(segments)
            h.update(weights)
            exposure[key].add(replace(row, tokens=tokens), anchors)

        positions = selected.positions
        if index % BATCH == 0:
            per_batch.append(0)
        per_batch[-1] += len(positions)
        labels.update(np.asarray([len(positions)], dtype="<i4"))
        labels.update(positions)
        labels.update(selected.alternatives)
        if counts["long_fragments"]:
            starts, stops = _predictor_ranges(row)
            longest = int(np.argmax(stops - starts))
            a, b = int(starts[longest]), int(stops[longest]) + 1
            original, swapped = x[a:b], selected.tokens[a:b]
            if (
                not np.array_equal(np.bincount(original[:PREFIX]), np.bincount(swapped[:PREFIX]))
                or not np.array_equal(x[:a], selected.tokens[:a])
                or not np.array_equal(x[a + PREFIX :], selected.tokens[a + PREFIX :])
                or np.any(positions + 1 < a + PREFIX + GAP)
                or np.any(positions + 1 >= b)
                or np.any(weights[positions] <= 0)
            ):
                raise ValueError("Unmatched prefix or invalid binding predictor")
            if counts["edits"] and (anchors.matches(original) or anchors.matches(swapped)):
                counts["overlap_fragments"] += 1
            if len(positions):
                fragment = hashlib.blake2b(original, digest_size=16).digest()
                # Count a repeated 64-token query plus answer only once, even
                # with another foil or in an otherwise different document.
                queries = {hashlib.blake2b(x[i - ANCHOR + 1 : i + 2], digest_size=16).digest() for i in positions}
                for group in groups:
                    group.fragments.add(fragment)
                    group.decisions.update(queries)
        for group in groups:
            group.counts.update(counts)

    failures = []
    if len(total.decisions) < MIN_DECISIONS or len(total.fragments) < MIN_FRAGMENTS:
        failures.append("insufficient_support")
    for key, group in domains.items():
        if not group.decisions:
            failures.append(f"no_{key}_support")
    if total.counts["overlap_fragments"] or exposure["swapped"].hits - exposure["original"].hits:
        failures.append("evaluation_overlap")
    views = {}
    for key, e in exposure.items():
        if not e.active_weight:
            raise ValueError("Empty supervision")
        views[key] = e.summary()
        del views[key]["overlap_hashes"]
    panel = hashlib.sha256()
    for span in sorted(anchors.spans):
        panel.update(span)
    identity = dict(
        recipe_sha256=digest(RECIPE),
        anchors_sha256=panel.hexdigest(),
        stream_sha256={key: h.hexdigest() for key, h in streams.items()},
        decisions_sha256=labels.hexdigest(),
    )
    return dict(
        **identity,
        fingerprint=digest(identity),
        anchors=len(anchors.spans),
        anchor_tokens=ANCHOR,
        exposure=views,
        decisions_per_batch=per_batch,
        total=total.summary(),
        domains={key: group.summary() for key, group in domains.items()},
        cells={key: group.summary() for key, group in cells.items()},
        limits=dict(distinct_decisions=MIN_DECISIONS, distinct_fragments=MIN_FRAGMENTS),
        failures=failures,
        passed=not failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=tuple(EVIDENCE_SEEDS), required=True)
    parser.add_argument("--updates", choices=(8, UPDATES), type=int, required=True)
    parser.add_argument("--corpus", nargs=7, required=True)
    args = parser.parse_args()
    if len(set(args.corpus)) != 7 or (args.updates == 8 and args.size != "d1024"):
        parser.error("Require seven distinct panels and d1024 for the eight-update audit")
    configure_coreweave_s3()
    seed = EVIDENCE_SEEDS[args.size]
    origin = DIRECT_65K[args.size][1]
    with jax.default_device(jax.devices("cpu")[0]), redirect_stdout(io.StringIO()):
        config = materialized_config(_pilot(args.size, seed, "full"), PUBLISHED_PREFIX)
        if args.updates == 8:
            # The eight-update audit uses the same loader with a distinct shuffle.
            seed = EVIDENCE_AUDIT_SEED
            config = replace(config, trainer=replace(config.trainer, data_seed=seed))
        if any(segment.value != BATCH for segment in config.trainer.trainer.batch_schedule.segments):
            raise ValueError("Expected 16 rows per optimizer update")
        tokenizer = config.data.the_tokenizer
        anchors = panel_anchors(tokenizer, args.corpus)
        if not anchors.spans:
            raise ValueError("Evaluation panels have no anchors")
        rows = islice(_rows(config, seed, origin), args.updates * BATCH)
        report = audit(rows, anchors, vocabulary(tokenizer.get_vocab(), tokenizer.all_special_ids))
    if report["total"]["rows"] != args.updates * BATCH:
        raise ValueError("Incomplete batch stream")
    report.update(size=args.size, origin=origin, updates=args.updates, seed=seed, sample_version=SAMPLE.version)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
