# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Redistribute 65K supervision within each document's long-context predictions."""

import dataclasses
import math
from collections.abc import Iterable, Iterator

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache

from experiments.grug.moe_hero_ep.train import GrugRunConfig, build_train_dataset

PREFIX_KEYS = 16_384
TAIL_KEYS = 49_152


def _predictor_ranges(example: GrugLmExample) -> tuple[np.ndarray, np.ndarray]:
    """Return [start, stop) positions with a following token in the same packed document."""
    segments = example.attn_mask.segment_ids
    if segments is None:
        return np.array([0]), np.array([example.tokens.size - 1])
    ids = np.asarray(segments[0])
    bounds = np.r_[0, np.flatnonzero(ids[:-1] != ids[1:]) + 1, len(ids)]
    valid = ids[bounds[:-1]] >= 0
    return bounds[:-1][valid], bounds[1:][valid] - 1


def reweight_example(example: GrugLmExample, *, factor: float) -> GrugLmExample:
    """Change the late-to-middle weight ratio while conserving each document's total."""
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Tail factor must be finite and positive")
    if factor == 1 or example.tokens.size <= TAIL_KEYS + 1:
        return example
    starts, stops = _predictor_ranges(example)
    weights = np.asarray(example.loss_weight)
    adjusted = None
    for index in np.flatnonzero(stops - starts > TAIL_KEYS):
        # Predictor i sees i-start+1 keys and scores token i+1. Leave the last
        # predictor at a document boundary intact even if its original weight is nonzero.
        start, stop = starts[index], stops[index]
        middle = slice(start + PREFIX_KEYS, start + TAIL_KEYS)
        late = slice(start + TAIL_KEYS, stop)
        a = weights[middle].sum(dtype=np.float64)
        b = weights[late].sum(dtype=np.float64)
        if not a or not b:
            continue
        if adjusted is None:
            adjusted = weights.copy()
        # Bound both unnormalized multipliers by one even for very large factors.
        mid_scale, late_scale = 1 / max(1, factor), min(1, factor)
        norm = (a + b) / (mid_scale * a + late_scale * b)
        adjusted[middle] *= mid_scale * norm
        adjusted[late] *= late_scale * norm
    if adjusted is None:
        return example
    return dataclasses.replace(example, loss_weight=jax.device_put(adjusted, example.loss_weight.sharding))


@dataclasses.dataclass(frozen=True, kw_only=True)
class TailDataConfig(LmDataConfig):
    """Wrap the final training splits, preserving shuffle, epoch slicing and validation."""

    tail_factor: float

    def _train_sets_and_caches(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        if self.tail_factor == 1:
            return datasets, caches
        return {name: ds.map(reweight_example, factor=self.tail_factor) for name, ds in datasets.items()}, caches


def with_tail_loss(data: LmDataConfig, *, factor: float) -> LmDataConfig:
    """Apply a factor to same-document predictions above 49,152 visible keys."""
    if factor == 1:
        return data
    if not data.block_cross_document_attention:
        raise ValueError("Tail loss requires document boundaries in the training mask")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return TailDataConfig(**fields, tail_factor=factor)


@dataclasses.dataclass
class LossMass:
    """Aggregate loss weights by visible keys, accounting for transitions and padding separately."""

    through_16k: float = 0.0
    over_16k_through_48k: float = 0.0
    over_48k: float = 0.0
    excluded: float = 0.0

    def add(self, example: GrugLmExample) -> None:
        starts, stops = _predictor_ranges(example)
        prefix = np.minimum(starts + PREFIX_KEYS, stops)
        tail = np.minimum(starts + TAIL_KEYS, stops)
        cumulative = np.r_[0.0, np.cumsum(np.asarray(example.loss_weight), dtype=np.float64)]
        self.through_16k += float(np.sum(cumulative[prefix] - cumulative[starts]))
        self.over_16k_through_48k += float(np.sum(cumulative[tail] - cumulative[prefix]))
        self.over_48k += float(np.sum(cumulative[stops] - cumulative[tail]))
        self.excluded += float(cumulative[-1] - np.sum(cumulative[stops] - cumulative[starts]))


@dataclasses.dataclass(frozen=True)
class TailAudit:
    rows: int
    changed_rows: int
    before: LossMass
    after: LossMass


def audit_rows(rows: Iterable[GrugLmExample], *, factor: float) -> TailAudit:
    """Measure realized weight redistribution on a single pass through unmodified training rows."""
    before, after = LossMass(), LossMass()
    count = changed = 0
    for row in rows:
        adjusted = reweight_example(row, factor=factor)
        before.add(row)
        after.add(adjusted)
        count += 1
        changed += int(adjusted is not row)
    return TailAudit(count, changed, before, after)


def mixture_rows(config: GrugRunConfig, *, rows: int) -> Iterator[GrugLmExample]:
    """Read rows from the phase origin using Grug's training key and absolute mixture offsets."""
    data = config.data
    trainer = config.trainer.trainer
    key = jax.random.split(jax.random.PRNGKey(trainer.seed))[0]
    if config.trainer.data_seed is not None:
        key = jax.random.PRNGKey(config.trainer.data_seed)
    mixture = build_train_dataset(
        data,
        max_seq_len=config.model.max_seq_len,
        batch_schedule=trainer.batch_schedule,
        key=key,
    )
    start = mixture.first_readable_index()
    dataset = mixture.as_sync_dataset()
    batch_size = trainer.batch_schedule.batch_size_at_step(data.mixture_start_step or 0)
    return (
        row
        for index in range(start, start + rows, batch_size)
        for row in dataset.get_batch(range(index, min(index + batch_size, start + rows)))
    )


def audit_mixture(config: GrugRunConfig, *, rows: int) -> TailAudit:
    """Read a phase's initial rows with Grug's data key and absolute batch offsets on CPU."""
    data = config.data
    if not isinstance(data, TailDataConfig):
        raise ValueError("A tail audit requires a non-unit --tail-factor")
    original = dataclasses.replace(config, data=dataclasses.replace(data, tail_factor=1.0))
    return audit_rows(mixture_rows(original, rows=rows), factor=data.tail_factor)
