# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reorder a fixed segment of a direct 65K run without changing the examples.

Pair four slots in the same Harrier cluster and quality cell, one short and
one long in each half of the segment. Both directions sample the same groups.
Long-first trades the early short slot for the late long one. Short-first
trades the opposite two slots. Unsplit streams stay in their original slots.
"""

import dataclasses
import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.schedule import BatchSchedule

logger = logging.getLogger(__name__)

SWAP_FRACTION = 0.10
SWAP_SEED = 169


class Order(StrEnum):
    LONG_FIRST = "long-first"
    SHORT_FIRST = "short-first"


@dataclass(frozen=True)
class Curriculum:
    order: Order
    restore_update: int
    stop_update: int

    def __post_init__(self):
        updates = self.stop_update - self.restore_update
        if self.restore_update <= 0 or updates <= 0 or updates % 2:
            raise ValueError("--curriculum needs a positive restore point and two equal halves in updates")


@dataclass(frozen=True)
class Audit:
    order: Order
    first_row: int
    half_rows: int
    available_pairs: int
    swaps: int
    original_long_rows: tuple[int, int]
    ordered_long_rows: tuple[int, int]
    permutation_sha256: str


def assignments(mix: MixtureDataset, start: int, stop: int) -> np.ndarray:
    """Read Levanter's packed source IDs and within-block slots relative to the mixture origin."""
    first, offset = divmod(start, mix.block_size)
    last = (stop - 1) // mix.block_size
    blocks = [mix._get_block(block) for block in range(first, last + 1)]
    return np.concatenate(blocks)[offset : offset + stop - start].astype(np.int64)


def plan(mix: MixtureDataset, spec: Curriculum, batch: int) -> tuple[np.ndarray, Audit]:
    """Compute a random-access permutation and a reproducible aggregate check without reading rows."""
    start, stop = spec.restore_update * batch, spec.stop_update * batch
    half = (stop - start) // 2
    streams = assignments(mix, start, stop) >> 16
    # Group by cell, then early short, early long, late short, late long.
    groups = defaultdict(lambda: ([], [], [], []))
    for i, stream in enumerate(streams):
        cell, _, bucket = mix.dataset_index[stream].partition("/")
        if bucket in ("short", "long"):
            groups[cell][2 * (i >= half) + (bucket == "long")].append(i)
    rng = np.random.default_rng(SWAP_SEED)
    capacity = sum(min(map(len, group)) for group in groups.values())
    swaps = round(half * SWAP_FRACTION)
    if not 0 < swaps <= capacity:
        raise ValueError(f"Cannot exchange {swaps} positions with {capacity} matched groups")
    candidates = []
    for group in groups.values():
        n = min(map(len, group))
        if n:
            candidates.append(np.stack([rng.permutation(positions)[:n] for positions in group], axis=1))
    selected = np.concatenate(candidates)[rng.choice(capacity, swaps, replace=False)]
    early, late = (0, 3) if spec.order == Order.LONG_FIRST else (1, 2)
    left, right = selected[:, early], selected[:, late]
    permutation = np.arange(stop - start, dtype=np.int64)
    permutation[left], permutation[right] = right, left

    is_long = np.array([name.endswith("/long") for name in mix.dataset_index])[streams]
    before = int(is_long[:half].sum()), int(is_long[half:].sum())
    after = int(is_long[permutation[:half]].sum()), int(is_long[permutation[half:]].sum())
    digest = hashlib.sha256(permutation.astype("<i8", copy=False).tobytes()).hexdigest()
    return permutation, Audit(spec.order, start, half, capacity, swaps, before, after, digest)


class OrderedMixture[T](MixtureDataset[T]):
    """Remap before Levanter resolves the source, block offset and any cyclic wrap."""

    def __init__(self, base: MixtureDataset[T], spec: Curriculum, batch: int):
        super().__init__(
            datasets=base.datasets,
            weights=base.weight_stages,
            block_size=base.block_size,
            key=base.key,
            first_index=base.first_index,
            stop_strategy=base.stop_strategy,
            randomize_blocks=base.randomize_blocks,
        )
        if len(base.weight_stages) != 1 or self.sequence_counts_before_block(1) != base.sequence_counts_before_block(1):
            raise ValueError("Curriculum requires an unchanged, single-stage mixture")
        self.permutation, self.audit = plan(self, spec, batch)
        if jax.process_index() == 0:
            logger.info("Harrier curriculum %s", json.dumps(dataclasses.asdict(self.audit)))

    def _relative_index(self, index: int) -> int:
        # Both get_batch and getitem_async use this path, even for out-of-order prefetch after a restart.
        relative = super()._relative_index(index)
        offset = relative - self.audit.first_row
        if 0 <= offset < len(self.permutation):
            return self.audit.first_row + int(self.permutation[offset])
        return relative


@dataclass(frozen=True, kw_only=True)
class CurriculumData(LmDataConfig):
    curriculum: Curriculum

    def train_mixture(
        self, Pos: Axis, batch_schedule: BatchSchedule, *, key: PRNGKeyArray
    ) -> OrderedMixture[GrugLmExample]:
        if self.prior_context_phases or self.mixture_start_step is None:
            raise ValueError("Curriculum requires a fresh mixture at the 4K handoff")
        base = super().train_mixture(Pos, batch_schedule, key=key)
        batch = batch_schedule.batch_size_at_step(self.mixture_start_step)
        end = self.mixture_start_step + self.curriculum.stop_update
        if batch_schedule.global_data_offset_by_step(end) != base.first_index + batch * self.curriculum.stop_update:
            raise ValueError("Curriculum requires the same global batch throughout")
        return OrderedMixture(base, self.curriculum, batch)


def with_curriculum(data: LmDataConfig, spec: Curriculum) -> CurriculumData:
    """Keep the original Harrier data settings and modify only the reader's ordering."""
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return CurriculumData(**fields, curriculum=spec)
