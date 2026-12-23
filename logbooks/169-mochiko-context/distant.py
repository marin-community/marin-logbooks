# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Emphasize next-token predictions supported only by distant exact repetitions."""

import dataclasses
import math

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache
from numpy.lib.stride_tricks import sliding_window_view

PREFIX = 4
WINDOW = 4096
_GRAM = PREFIX + 1
_POWERS = np.array([pow(1_000_003, i, 1 << 64) for i in range(_GRAM)], dtype=np.uint64)


def _document_predictors(tokens: np.ndarray) -> np.ndarray:
    """Find predictors whose nearest previous full n-gram ends over WINDOW tokens earlier."""
    grams = sliding_window_view(tokens.astype(np.uint64, copy=False), _GRAM)
    # Sort a compact fingerprint and position together. Within each group the preceding
    # row is the nearest match, so even one recent copy rules out a distant repeat.
    bits = (len(grams) - 1).bit_length()
    mask = (1 << bits) - 1
    keys = (grams @ _POWERS) << bits
    keys |= np.arange(len(grams), dtype=np.uint64)
    keys.sort()
    repeated = np.flatnonzero((keys[1:] ^ keys[:-1]) <= mask)
    prior = (keys[repeated] & mask).astype(np.intp)
    current = (keys[repeated + 1] & mask).astype(np.intp)
    # A collision can separate true copies. Restore exact, stable order in that case.
    if not np.array_equal(grams[prior], grams[current]):
        order = np.lexsort(grams.T)
        equal = np.all(grams[order[1:]] == grams[order[:-1]], axis=1)
        prior, current = order[:-1][equal], order[1:][equal]
    return current[current - prior > WINDOW] + PREFIX - 1


def distant_predictors(example: GrugLmExample) -> np.ndarray:
    """Return loss positions for distant repeats within contiguous, non-padding documents."""
    tokens = np.asarray(example.tokens)
    segments = example.attn_mask.segment_ids
    ids = None if segments is None else np.asarray(segments[0])
    if ids is None:
        bounds = np.array([0, len(tokens)])
    else:
        bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(tokens)]
    matches = []
    # A 16K row can contain at most three eligible documents.
    for index in np.flatnonzero(np.diff(bounds) > WINDOW + _GRAM):
        start, end = bounds[index], bounds[index + 1]
        if ids is not None and ids[start] < 0:
            continue
        matches.append(start + _document_predictors(tokens[start:end]))
    return np.concatenate(matches) if matches else np.empty(0, dtype=np.intp)


def reweight_example(example: GrugLmExample, *, factor: float) -> GrugLmExample:
    """Multiply selected weights and restore the original row mass on the host."""
    positions = distant_predictors(example)
    if not len(positions):
        return example
    weights = np.asarray(example.loss_weight)
    if not weights[positions].any():
        return example
    adjusted = weights.astype(np.float64)
    total = adjusted.sum()
    adjusted[positions] *= factor
    adjusted *= total / adjusted.sum()
    result = jax.device_put(adjusted.astype(weights.dtype), example.loss_weight.sharding)
    return dataclasses.replace(example, loss_weight=result)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DistantDataConfig(LmDataConfig):
    distant_factor: float

    def _train_sets_and_caches(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        # Wrap after validation splits, shuffling and epoch slicing. Grug needs the
        # resulting MixtureDataset itself for its step offsets and sampling diagnostics.
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        return {name: ds.map(reweight_example, factor=self.distant_factor) for name, ds in datasets.items()}, caches


def with_distant_loss(data: LmDataConfig, *, factor: float) -> LmDataConfig:
    """Apply a relative loss multiplier to distant evidence on training rows only."""
    if not math.isfinite(factor) or factor < 1:
        raise ValueError("The distant loss factor must be finite and at least one")
    if factor == 1:
        return data
    if not data.block_cross_document_attention:
        raise ValueError("Distant loss requires document boundaries in the training attention mask")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _DistantDataConfig(**fields, distant_factor=factor)
