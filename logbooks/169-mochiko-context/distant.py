# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Emphasize distant repeats of a four-token prefix, optionally including the target in the match.

Prefix eligibility uses no target values. Restoring each training row's total weight still
uses the selected mass across the entire row, including later predictions.
"""

import dataclasses
import math
from collections.abc import Iterable
from enum import StrEnum

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache
from numpy.lib.stride_tricks import sliding_window_view

from experiments.grug.moe_hero_ep.train import GrugRunConfig

from .tail import PREFIX_KEYS, mixture_rows

PREFIX = 4
WINDOW = 4096
_GRAM = PREFIX + 1
_POWERS = np.array([pow(1_000_003, i, 1 << 64) for i in range(_GRAM)], dtype=np.uint64)


class DistantMatch(StrEnum):
    FULL = "full"
    PREFIX = "prefix"


def _document_pairs(tokens: np.ndarray, match: DistantMatch, window: int) -> np.ndarray:
    """Return the previous and current predictor indices of distant nearest matches."""
    # Reserve a same-document target even when only the preceding four tokens form the key.
    grams = sliding_window_view(tokens.astype(np.uint64, copy=False), _GRAM)
    if match == DistantMatch.PREFIX:
        grams = grams[:, :PREFIX]
    # Sort a compact fingerprint and position together. Within each group the preceding
    # row is the nearest match, so even one recent copy rules out a distant repeat.
    bits = (len(grams) - 1).bit_length()
    mask = (1 << bits) - 1
    keys = (grams @ _POWERS[: grams.shape[1]]) << bits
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
    distant = current - prior > window
    return np.stack((prior[distant], current[distant])) + PREFIX - 1


def _distant_pairs(example: GrugLmExample, match: DistantMatch) -> np.ndarray:
    tokens = np.asarray(example.tokens)
    segments = example.attn_mask.segment_ids
    ids = None if segments is None else np.asarray(segments[0])
    if ids is None:
        bounds = np.array([0, len(tokens)])
    else:
        bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(tokens)]
    matches = []
    window = PREFIX_KEYS if match == DistantMatch.PREFIX else WINDOW
    for index in np.flatnonzero(np.diff(bounds) > window + _GRAM):
        start, end = bounds[index], bounds[index + 1]
        if ids is not None and ids[start] < 0:
            continue
        matches.append(start + _document_pairs(tokens[start:end], match, window))
    return np.concatenate(matches, axis=1) if matches else np.empty((2, 0), dtype=np.intp)


def distant_predictors(example: GrugLmExample, *, match: DistantMatch = DistantMatch.FULL) -> np.ndarray:
    """Return loss positions for distant repeats within contiguous, non-padding documents."""
    return _distant_pairs(example, match)[1]


def _reweight_positions(example: GrugLmExample, positions: np.ndarray, factor: float) -> GrugLmExample:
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


def reweight_example(example: GrugLmExample, *, factor: float, match: DistantMatch = DistantMatch.FULL) -> GrugLmExample:
    """Multiply selected weights and restore the original row mass on the host."""
    return _reweight_positions(example, distant_predictors(example, match=match), factor)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DistantDataConfig(LmDataConfig):
    distant_factor: float
    match: DistantMatch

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
        if self.distant_factor == 1:
            return datasets, caches
        return {
            name: ds.map(reweight_example, factor=self.distant_factor, match=self.match) for name, ds in datasets.items()
        }, caches


def with_distant_loss(data: LmDataConfig, *, factor: float, match: DistantMatch = DistantMatch.FULL) -> LmDataConfig:
    """Apply a relative loss multiplier to distant evidence on training rows only."""
    if not math.isfinite(factor) or factor < 1:
        raise ValueError("The distant loss factor must be finite and at least one")
    if factor == 1:
        return data
    if not data.block_cross_document_attention:
        raise ValueError("Distant loss requires document boundaries in the training attention mask")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _DistantDataConfig(**fields, distant_factor=factor, match=match)


@dataclasses.dataclass
class PrefixAudit:
    """Count scored predictions and their loss mass. Successors refer to the nearest previous prefix."""

    rows: int = 0
    changed_rows: int = 0
    scored: int = 0
    selected: int = 0
    matched_successors: int = 0
    conflicting_successors: int = 0
    total_weight_before: float = 0.0
    total_weight_after: float = 0.0
    selected_weight_before: float = 0.0
    selected_weight_after: float = 0.0


def audit_prefix_rows(rows: Iterable[GrugLmExample], *, factor: float) -> PrefixAudit:
    """Compare successors only after computing eligibility and adjusting the loss."""
    report = PrefixAudit()
    for row in rows:
        prior, current = _distant_pairs(row, DistantMatch.PREFIX)
        adjusted = _reweight_positions(row, current, factor)
        before = np.asarray(row.loss_weight)
        after = np.asarray(adjusted.loss_weight)
        scored = before[current] > 0
        tokens = np.asarray(row.tokens)
        same = tokens[prior[scored] + 1] == tokens[current[scored] + 1]
        report.rows += 1
        report.changed_rows += int(adjusted is not row)
        report.scored += int(np.count_nonzero(before > 0))
        report.selected += len(same)
        report.matched_successors += int(np.count_nonzero(same))
        report.conflicting_successors += int(np.count_nonzero(~same))
        report.total_weight_before += float(before.sum(dtype=np.float64))
        report.total_weight_after += float(after.sum(dtype=np.float64))
        report.selected_weight_before += float(before[current].sum(dtype=np.float64))
        report.selected_weight_after += float(after[current].sum(dtype=np.float64))
    return report


def audit_prefix_mixture(config: GrugRunConfig, *, rows: int) -> PrefixAudit:
    """Audit the phase's first training rows in the same order as Grug."""
    data = config.data
    if not isinstance(data, _DistantDataConfig) or data.match != DistantMatch.PREFIX:
        raise ValueError("A prefix audit requires --prefix-factor")
    original = dataclasses.replace(config, data=dataclasses.replace(data, distant_factor=1.0))
    return audit_prefix_rows(mixture_rows(original, rows=rows), factor=data.distant_factor)
