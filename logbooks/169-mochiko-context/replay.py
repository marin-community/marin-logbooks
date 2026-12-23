# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay distant spans of the same training document in place on the data loader CPU."""

import dataclasses
import hashlib
from collections.abc import Iterator

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache

BLOCK_SIZE = 64
MIN_GAP = 4_608
_MIN_DOCUMENT = 2 * BLOCK_SIZE + MIN_GAP + 2  # Keep both edge tokens.
_ATTEMPTS_PER_COPY = 8


def _pairs(
    tokens: np.ndarray, weights: np.ndarray, fraction: float, rng: np.random.Generator
) -> Iterator[tuple[int, int]]:
    """Draw uniform destinations and uniform eligible earlier sources within one document."""
    # Stochastic rounding keeps the expected token fraction across document lengths.
    count = int(len(tokens) * fraction / BLOCK_SIZE + rng.random())
    if not count:
        return
    starts = np.arange(1, len(tokens) - BLOCK_SIZE)
    # Both joins and all interior predictions must have positive weight.
    if np.any(weights[:-1] == 0):
        masked = np.cumsum(np.r_[False, weights == 0], dtype=np.int32)
        starts = starts[masked[starts + BLOCK_SIZE] == masked[starts - 1]]
    lag = BLOCK_SIZE + MIN_GAP
    if not len(starts) or starts[-1] - starts[0] < lag:
        return
    candidates = starts[np.searchsorted(starts, starts[0] + lag) :]
    attempts = min(len(candidates), _ATTEMPTS_PER_COPY * count)
    destinations = rng.choice(candidates, size=attempts, replace=False)
    source_counts = np.searchsorted(starts, destinations - lag, side="right")
    sources = starts[rng.integers(source_counts)]
    blocked = np.zeros(len(tokens), dtype=bool)
    for src, dst in zip(sources, destinations, strict=True):
        if blocked[src] or blocked[dst]:
            continue
        if np.array_equal(tokens[src : src + BLOCK_SIZE], tokens[dst : dst + BLOCK_SIZE]):
            continue
        # Reserve both spans, including one intact token between neighboring spans.
        for start in (src, dst):
            blocked[max(0, start - BLOCK_SIZE) : start + BLOCK_SIZE + 1] = True
        yield int(src), int(dst)
        count -= 1
        if not count:
            return


def replay_example(example: GrugLmExample, *, fraction: float) -> GrugLmExample:
    """Copy earlier text in long contiguous segments, preserving every untouched prediction weight."""
    if not 0 <= fraction <= 0.5:
        raise ValueError("Disjoint source and replay blocks require a fraction between 0 and 0.5")
    if not fraction or example.tokens.size < _MIN_DOCUMENT:
        return example
    segments = example.attn_mask.segment_ids
    if segments is None:
        bounds = np.array([0, example.tokens.size])
        eligible = np.array([0])
    else:
        ids = np.asarray(segments[0])
        bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        eligible = np.flatnonzero((np.diff(bounds) >= _MIN_DOCUMENT) & (ids[bounds[:-1]] >= 0))
    if not len(eligible):
        return example

    original = np.asarray(example.tokens)
    weights = np.asarray(example.loss_weight)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Replay requires finite, nonnegative loss weights")
    # A repeated row receives identical splices across hosts, shuffles and restarts.
    digest = hashlib.blake2b(original, digest_size=8, person=b"replay169").digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    tokens = original.copy()
    adjusted = weights.copy()
    changed = False
    for index in eligible:
        lo, hi = bounds[index : index + 2]
        for src, dst in _pairs(original[lo:hi], weights[lo:hi], fraction, rng):
            source, start = lo + src, lo + dst
            end = start + BLOCK_SIZE
            tokens[start:end] = original[source : source + BLOCK_SIZE]
            # Weight i predicts token i+1. Return both artificial joins' loss mass
            # to the 63 real within-copy predictions, preserving their relative weights.
            interior = adjusted[start : end - 1]
            jumps = float(weights[start - 1]) + float(weights[end - 1])
            interior *= 1 + jumps / interior.sum(dtype=np.float64)
            adjusted[start - 1] = adjusted[end - 1] = 0
            changed = True
    if not changed:
        return example
    return dataclasses.replace(
        example,
        tokens=jax.device_put(tokens, example.tokens.sharding),
        loss_weight=jax.device_put(adjusted, example.loss_weight.sharding),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ReplayDataConfig(LmDataConfig):
    replay_fraction: float

    def _train_sets_and_caches(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        return {name: ds.map(replay_example, fraction=self.replay_fraction) for name, ds in datasets.items()}, caches


def with_replay(data: LmDataConfig, *, fraction: float) -> LmDataConfig:
    """Apply replay after train/validation splitting, shuffling and simulated epoch slicing."""
    if not fraction:
        return data
    if not data.block_cross_document_attention:
        raise ValueError("Replay requires document boundaries in the training attention mask")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _ReplayDataConfig(**fields, replay_fraction=fraction)
