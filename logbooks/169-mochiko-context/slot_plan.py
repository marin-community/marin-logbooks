# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the same fragmented 65K Harrier slots for two replacement treatments.

The hashes identify unique original rows within the planned training horizon.
The tokens array supplies an intact later row from the same /long cell for H.
N uses the same hash order to assign alternating natural sources by index.
Keep this archive private. Exact anchor and row checks cannot exclude partial
matches, reuse elsewhere in training, or different excerpts of one document.
"""

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice

import jax
import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.harrier_long_context_mix import LONG_CONTEXT_THRESHOLD
from experiments.grug.moe_hero_ep.train import GrugRunConfig, build_train_dataset

from .natural_rows import _validate_paths
from .pool_audit import HIGH_KEYS, Anchors, Exposure, panel_anchors
from .tail import TAIL_KEYS, mixture_rows
from .train import PUBLISHED_PREFIX, Accelerator, Attention, Handoff16K, LongMix, pilot

SEED = 169


@dataclass(frozen=True)
class Slot:
    index: int
    source: str
    digest: bytes
    mass: np.ndarray
    intact_mass: np.ndarray


def named_rows(config: GrugRunConfig, rows: int) -> Iterator[tuple[str, GrugLmExample]]:
    """Pair the actual Grug reader with its source assignments, starting at the phase origin."""
    trainer = config.trainer.trainer
    key = jax.random.split(jax.random.PRNGKey(trainer.seed))[0]
    if config.trainer.data_seed is not None:
        key = jax.random.PRNGKey(config.trainer.data_seed)
    mix = build_train_dataset(
        config.data, max_seq_len=config.model.max_seq_len, batch_schedule=trainer.batch_schedule, key=key
    )
    # mixture_rows starts at first_readable_index(). Block assignments are relative to it.
    for i, row in enumerate(mixture_rows(config, rows=rows)):
        block, offset = divmod(i, mix.block_size)
        yield mix.dataset_index[mix._get_block(block)[offset] >> 16], row


def _measure(row: GrugLmExample, anchors: Anchors) -> Exposure:
    exposure = Exposure()
    exposure.add(row, anchors)
    return exposure


def _mass(totals: np.ndarray) -> dict:
    active, late, tail = totals
    return dict(
        active_weight=float(active),
        weight_after_48k=float(late),
        weight_after_63k=float(tail),
        after_48k=float(late / active) if active else None,
        after_63k=float(tail / active) if active else None,
    )


def plan(
    rows: Iterable[tuple[str, GrugLmExample]], anchors: Anchors, *, horizon: int, max_pairs: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Match without replacement, prioritizing a uniform permutation of eligible original slots."""
    if horizon <= 0 or max_pairs <= 0:
        raise ValueError("Require a positive horizon and replacement cap")
    stream = iter(rows)
    counts: Counter[bytes] = Counter()
    originals = []
    before = np.zeros(3)
    hits = set()
    long_rows: int = 0
    fragmented: int = 0
    for index, (source, row) in enumerate(islice(stream, horizon)):
        digest = hashlib.sha256(np.asarray(row.tokens, dtype=np.int32).tobytes()).digest()
        counts[digest] += 1
        info = _measure(row, anchors)
        mass = np.array([info.active_weight, info.after_48k, info.after_63k])
        before += mass
        hits.update(info.hits)
        if not source.endswith("/long"):
            continue
        long_rows += 1
        segments = row.attn_mask.segment_ids
        if info.intact or segments is None or np.any(np.asarray(segments[0]) < 0):
            continue
        fragmented += 1
        if not info.hits:
            # Both H and N keep the original loss mask and remove internal boundaries.
            weights = np.asarray(row.loss_weight, dtype=np.float64)[:-1]
            intact = np.array([weights.sum(), weights[TAIL_KEYS:].sum(), weights[HIGH_KEYS:].sum()])
            originals.append(Slot(index, source, digest, mass, intact))
    if counts.total() != horizon:
        raise ValueError("Incomplete training horizon")
    # A content-keyed replacement would edit every occurrence of a repeated row.
    slots = [slot for slot in originals if counts[slot.digest] == 1]
    if not slots:
        raise ValueError("No unique clean fragmented /long rows")
    rng = np.random.default_rng(SEED)
    rng.shuffle(slots)
    waiting: dict[str, deque[int]] = defaultdict(deque)
    for rank, slot in enumerate(slots):
        waiting[slot.source].append(rank)

    cap = min(len(slots), max_pairs)
    matches: dict[int, np.ndarray] = {}
    seen = set()
    used = set()
    supply = Counter(scanned=0, long_rows=0, intact=0, in_horizon=0, duplicates=0, overlap=0, matched=0)
    for source, row in stream:
        supply["scanned"] += 1
        if not source.endswith("/long"):
            continue
        supply["long_rows"] += 1
        info = _measure(row, anchors)
        if not info.intact:
            continue
        supply["intact"] += 1
        ids = np.asarray(row.tokens, dtype=np.int32)
        digest = hashlib.sha256(ids.tobytes()).digest()
        if digest in counts:
            supply["in_horizon"] += 1
            continue
        if info.hits:
            supply["overlap"] += 1
            continue
        if digest in seen:
            supply["duplicates"] += 1
        seen.add(digest)
        if digest in used or not waiting.get(source):
            continue
        used.add(digest)
        rank = waiting[source].popleft()
        supply["matched"] += 1
        matches[rank] = ids.copy()
        # Keep at most one archive's worth of token rows. Prefer a late-arriving
        # cell with a higher priority over the first cells to supply enough donors.
        if len(matches) > cap:
            del matches[max(matches)]
        if len(matches) == cap and max(matches) < cap:
            break
    if not matches:
        raise ValueError(f"No intact same-cell replacements in scan: {dict(supply)}")

    order = rng.permutation(sorted(matches))
    chosen = [slots[i] for i in order]
    hashes = np.frombuffer(b"".join(slot.digest for slot in chosen), np.uint8).reshape(len(order), 32)
    tokens = np.stack([matches[i] for i in order])
    removed = np.sum([slot.mass for slot in chosen], axis=0)
    added = np.sum([slot.intact_mass for slot in chosen], axis=0)
    report = dict(
        seed=SEED,
        anchors=len(anchors.spans),
        anchors_sha256=hashlib.sha256(b"".join(sorted(anchors.spans))).hexdigest(),
        horizon=horizon,
        long_rows=long_rows,
        fragmented_long=fragmented,
        repeated_rows=horizon - len(counts),
        repeated_candidates=len(originals) - len(slots),
        overlap=Counter(source for source, _ in hits),
        overlapping_candidates=fragmented - len(originals),
        eligible=len(slots),
        eligible_cells=len(waiting),
        supply=dict(supply, unique_clean=len(seen)),
        selected=len(order),
        selected_cells=len({s.source for s in chosen}),
        selected_by_quarter=np.bincount([4 * s.index // horizon for s in chosen], minlength=4).tolist(),
        replaced_share=len(order) / horizon,
        before=_mass(before),
        after=_mass(before - removed + added),
        selected_before=_mass(removed),
        selected_after=_mass(added),
    )
    return hashes, tokens, report


def archive(hashes: np.ndarray, tokens: np.ndarray) -> bytes:
    """Encode only the original SHA-256 digests and corresponding intact H rows."""
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, hashes=hashes, tokens=tokens)
        return buffer.getvalue()


def slot_config(size: str, updates: int) -> tuple[GrugRunConfig, int]:
    """Resolve the common handoff and number of rows consumed by the specified budget."""
    large = size == "d2048"
    run = pilot(
        size,
        phase="65k",
        updates=updates,
        mix=LongMix(16.0),
        attention=Attention.GROWING,
        accelerator=Accelerator.GB200 if large else Accelerator.H100,
        from_16k=Handoff16K(4.0, 2048, at_update=(8, 32, 128, 256, 512, 1024)) if large else None,
        version="2026.12.23",
        wandb_mode="offline",
    )
    config = materialized_config(run, PUBLISHED_PREFIX)
    schedule = config.trainer.trainer.batch_schedule
    start = config.data.mixture_start_step or 0
    horizon = schedule.global_data_offset_by_step(start + updates) - schedule.global_data_offset_by_step(start)
    return config, horizon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("d768", "d1024", "d2048"), required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--max-pairs", type=int, required=True)
    parser.add_argument("--scan-rows", type=int, help="Future rows to search, default one additional horizon")
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    _validate_paths(args.out, args.corpus)
    configure_coreweave_s3()
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    config, horizon = slot_config(args.size, args.updates)
    tokenizer = config.data.the_tokenizer
    anchors = panel_anchors(tokenizer, args.corpus)
    if not anchors.spans:
        raise ValueError("No screening anchors in the supplied panels")
    scan = horizon if args.scan_rows is None else args.scan_rows
    if scan <= 0 or not config.data.block_cross_document_attention:
        raise ValueError("Require a positive scan budget and document boundaries")
    hashes, tokens, report = plan(named_rows(config, horizon + scan), anchors, horizon=horizon, max_pairs=args.max_pairs)
    if tokens.shape != (len(hashes), LONG_CONTEXT_THRESHOLD):
        raise ValueError("Unexpected replacement width")
    if tokens.min() < 0 or tokens.max() >= len(tokenizer) or np.any(tokens[:, :-1] == tokenizer.eos_token_id):
        raise ValueError("Invalid token or internal EOS in intact Harrier row")
    blob = archive(hashes, tokens)
    report.update(
        size=args.size,
        updates=args.updates,
        max_pairs=args.max_pairs,
        scan_budget=scan,
        rows_sha256=hashlib.sha256(blob).hexdigest(),
    )
    summary = json.dumps(report, allow_nan=False)
    fs.pipe_file(key, blob)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
