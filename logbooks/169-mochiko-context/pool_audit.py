# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare 65K or 262K mixture slots and scan training text for fixed evaluation anchors.

Run on CPU with the same read-only cache as training. The trainer never reads the
evaluation files. Only aggregate counts and digests of matching document IDs leave the job.
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from numpy.lib.stride_tricks import sliding_window_view
from rigging.filesystem.s3_compat import configure_coreweave_s3

from .corpus import encode
from .measure import read_examples
from .tail import TAIL_KEYS, _predictor_ranges, mixture_rows
from .train import PUBLISHED_PREFIX, Accelerator, Attention, LongMix, pilot

HIGH_KEYS = 63 * 1024
EXTENDED_CAPS_K = (64, 128, 192, 255)
ANCHOR = 64
PREFIX_POWERS = np.array([1, 1000003, 1000033, 1000037], np.uint64)
TABLE = 1 << 21
SAMPLE_STRIDE = 1024


def overlap_digest(dataset_hash: str, uid: str) -> str:
    """Match one evaluation ID to the audit without putting IDs in training logs."""
    return hashlib.sha256((dataset_hash + uid).encode()).hexdigest()


def overlapping_uid(dataset_hash: str, uids: Iterable[str], digest: str) -> str:
    """Resolve one audit hit for a paired leave-one-out comparison."""
    matches = {uid for uid in uids if overlap_digest(dataset_hash, uid) == digest}
    if len(matches) != 1:
        raise ValueError("Expected exactly one overlapping document in the evaluation panel")
    return matches.pop()


def _slots(tokens: np.ndarray) -> np.ndarray:
    """Prefilter on four tokens. Count matches only after exact comparison of the entire span."""
    prefixes = sliding_window_view(tokens.astype(np.uint64, copy=False), len(PREFIX_POWERS))
    return (prefixes @ PREFIX_POWERS) & (TABLE - 1)


@dataclass
class Anchors:
    spans: dict[bytes, set[tuple[str, str]]] = field(default_factory=dict)
    slots: np.ndarray = field(default_factory=lambda: np.zeros(TABLE, dtype=bool))

    def add(self, source: str, uid: str, tokens: np.ndarray) -> None:
        """Index non-overlapping chunks, plus the rightmost chunk for each evaluation continuation."""
        if len(tokens) < ANCHOR:
            raise ValueError("Anchor needs more preceding context")
        for right in range(len(tokens), ANCHOR - 1, -ANCHOR):
            span = tokens[right - ANCHOR : right].astype(np.int32, copy=False)
            self.spans.setdefault(span.tobytes(), set()).add((source, uid))
            self.slots[_slots(span[: len(PREFIX_POWERS)])] = True

    def matches(self, tokens: np.ndarray) -> set[tuple[str, str]]:
        result = set()
        if len(tokens) < ANCHOR:
            return result
        tokens = tokens.astype(np.int32, copy=False)
        for i in np.flatnonzero(self.slots[_slots(tokens)[: len(tokens) - ANCHOR + 1]]):
            span = tokens[i : i + ANCHOR].tobytes()
            if span in self.spans:
                result.update(self.spans[span])
        return result


@dataclass
class Exposure:
    rows: int = 0
    intact: int = 0
    reaches_63k: int = 0
    active_weight: float = 0.0
    after_48k: float = 0.0
    after_63k: float = 0.0
    beyond: dict[int, float] = field(default_factory=dict)
    sampled_spans: int = 0
    distinct_spans: set[bytes] = field(default_factory=set)
    row_ids: set[bytes] = field(default_factory=set)
    hits: set[tuple[str, str]] = field(default_factory=set)

    def add(self, row: GrugLmExample, anchors: Anchors) -> None:
        """Measure valid same-segment predictions. Rows can contain many packed documents."""
        tokens = np.asarray(row.tokens, dtype=np.int32)
        starts, stops = _predictor_ranges(row)
        cumulative = np.r_[0.0, np.cumsum(np.asarray(row.loss_weight), dtype=np.float64)]
        self.rows += 1
        self.intact += int(len(starts) == 1 and starts[0] == 0 and stops[0] == len(tokens) - 1)
        self.reaches_63k += int(np.any(stops - starts > HIGH_KEYS))
        self.active_weight += float(np.sum(cumulative[stops] - cumulative[starts]))
        self.after_48k += float(np.sum(cumulative[stops] - cumulative[np.minimum(starts + TAIL_KEYS, stops)]))
        self.after_63k += float(np.sum(cumulative[stops] - cumulative[np.minimum(starts + HIGH_KEYS, stops)]))
        for cap in EXTENDED_CAPS_K:
            if len(tokens) > cap * 1024:
                cut = np.minimum(starts + cap * 1024, stops)
                self.beyond[cap] = self.beyond.get(cap, 0.0) + float(np.sum(cumulative[stops] - cumulative[cut]))
        self.hits.update(anchors.matches(tokens))
        self.row_ids.add(hashlib.blake2b(tokens.tobytes(), digest_size=16).digest())
        if len(tokens) >= ANCHOR:
            # Sample aligned spans, including packing boundaries, as a duplication indicator.
            for block in sliding_window_view(tokens, ANCHOR)[::SAMPLE_STRIDE]:
                self.distinct_spans.add(block.tobytes())
                self.sampled_spans += 1

    def summary(self) -> dict:
        return dict(
            rows=self.rows,
            intact=self.intact,
            reaches_63k=self.reaches_63k,
            after_48k=self.after_48k / self.active_weight,
            after_63k=self.after_63k / self.active_weight,
            **{f"after_{cap}k": weight / self.active_weight for cap, weight in self.beyond.items()},
            repeated_rows=self.rows - len(self.row_ids),
            repeated_fraction=1 - len(self.distinct_spans) / self.sampled_spans,
            overlap=Counter(source for source, _ in self.hits),
            overlap_hashes=sorted(uid for _, uid in self.hits),
        )


def compare(control: Iterable[GrugLmExample], candidate: Iterable[GrugLmExample], anchors: Anchors) -> dict:
    """Compare two unmodified row streams at the same global indices."""
    old, new = Exposure(), Exposure()
    changed_rows = 0
    for a, b in zip(control, candidate, strict=True):
        changed_rows += int(not np.array_equal(np.asarray(a.tokens), np.asarray(b.tokens)))
        old.add(a, anchors)
        new.add(b, anchors)
    return dict(
        control=old.summary(),
        candidate=new.summary(),
        changed_rows=changed_rows,
        added_overlap=Counter(source for source, _ in new.hits - old.hits),
    )


def panel_anchors(tokenizer, paths: list[str]) -> Anchors:
    """Index target spans across the supplied panels without reading scores."""
    anchors = Anchors()
    for path in paths:
        digest, examples = read_examples(path, limit=0, sources=None)
        for ex in examples:
            if ex.source == "lookup":
                continue
            # A short target includes a few tokens of its directly preceding prompt.
            tokens = encode(tokenizer, ex.prompts["4k"][-512:] + ex.target)
            target_len = len(encode(tokenizer, ex.target))
            anchors.add(ex.source, overlap_digest(digest, ex.uid), np.asarray(tokens[-max(target_len, ANCHOR) :]))
    return anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--size", required=True)
    parser.add_argument("--phase", choices=("65k", "262k"), default="65k")
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--long-weight", type=float, required=True)
    parser.add_argument("--long-pool-min", type=int, required=True)
    parser.add_argument("--data-seed", type=int)
    args = parser.parse_args()
    configure_coreweave_s3()
    direct = args.phase == "262k"
    pair = [
        materialized_config(
            pilot(
                args.size,
                phase=args.phase,
                updates=args.updates,
                mix=LongMix(args.long_weight),
                attention=Attention.INHERIT if direct else Attention.GROWING,
                from_direct_65k=direct,
                accelerator=Accelerator.GB200 if direct and args.size == "d2048" else Accelerator.H100,
                long_pool_min=t,
                data_seed=args.data_seed,
                version="2026.12.23",
                wandb_mode="offline",
            ),
            PUBLISHED_PREFIX,
        )
        for t in [None, args.long_pool_min]
    ]
    tokenizer = pair[0].data.the_tokenizer
    anchors = panel_anchors(tokenizer, args.corpus)
    schedule = pair[0].trainer.trainer.batch_schedule
    rows = args.updates * schedule.batch_size_at_step(pair[0].data.mixture_start_step or 0)
    report = compare(mixture_rows(pair[0], rows=rows), mixture_rows(pair[1], rows=rows), anchors)
    print(json.dumps(dict(report, anchors=len(anchors.spans)), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
