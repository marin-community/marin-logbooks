# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use longer source documents for existing Harrier long slots at 65K or 262K.

The control threshold still determines the mixture and the short streams. Only
the reader behind each eligible long stream changes, before shuffle and slicing.
"""

import dataclasses
from collections.abc import Mapping

from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import CausalLmDataset, LengthSkewDatasetComponent, LmDataConfig
from levanter.data.text.length_bucket import (
    LengthBucket,
    LengthBucketIndex,
    LengthBucketTokenSeqDataset,
    load_bucket_length_stats,
)
from levanter.store.cache import TreeCache

from experiments.grug.moe_hero_ep.harrier_long_context_mix import LONG_CONTEXT_THRESHOLD
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K


@dataclasses.dataclass(frozen=True)
class CellSupply:
    cell: str
    expected_rows: float
    expected_long_rows: float
    required_long_rows: int
    control_long_rows: int
    candidate_long_rows: int

    @property
    def use_candidate(self) -> bool:
        return 0 < self.required_long_rows <= self.candidate_long_rows


@dataclasses.dataclass(frozen=True)
class LongPoolReport:
    """Expected draws and supply after simulated epoch slicing, in training rows."""

    seq_len: int
    min_tokens: int
    pilot_rows: int
    guarded_rows: int
    expected_long_rows: float
    expected_replaced_rows: float
    cells: list[CellSupply]


@dataclasses.dataclass(frozen=True, kw_only=True)
class LongPoolDataConfig(LmDataConfig):
    min_tokens: int
    pilot_rows: int
    seq_len: int = dataclasses.field(default=LCE_65K.seq_len, metadata={"fingerprint_omit_value": LCE_65K.seq_len})

    def guarded_counts(self) -> tuple[int, dict[str, int]]:
        """Use the real integer mixture allocation with only dataset names and length statistics."""
        weights = self._training_weights(self.seq_len)
        if isinstance(weights, list):
            if len(weights) != 1 or weights[0][0] != 0:
                raise ValueError("The long pool requires a single cooldown mixture")
            weights = weights[0][1]
        if not weights:
            raise ValueError("The long pool requires explicit sampling weights")
        # Keep build_token_datasets order, including its tie break for integer block remainders.
        sources = {}
        for cell, component in self.components.items():
            if isinstance(component, LengthSkewDatasetComponent):
                names = [f"{cell}/{bucket}" for bucket in LengthBucket]
            else:
                names = [cell]
            for name in names:
                if weights.get(name, 0) > 0:
                    sources[name] = ListAsyncDataset([])
        block = self.mixture_block_size
        mixture = MixtureDataset(datasets=sources, weights=weights, block_size=block, key=0)
        # A partly read block can draw any of its per-source indices after permutation.
        blocks = -(-self.pilot_rows // block)
        return blocks * block, mixture.sequence_counts_before_block(blocks)

    def build_token_datasets(self, caches: Mapping[str, TreeCache[dict]], Pos: Axis, *, split: str):
        if split == "train" and Pos.size != self.seq_len:
            raise ValueError("The long-pool supply guard and training rows must use the same sequence length")
        datasets = super().build_token_datasets(caches, Pos, split=split)
        if split != "train":
            return datasets
        for supply in long_pool_report(self).cells:
            if not supply.use_candidate:
                continue
            component = self.components[supply.cell]
            assert isinstance(component, LengthSkewDatasetComponent)
            stats = load_bucket_length_stats(component.stats_path)
            index = LengthBucketIndex(
                caches[supply.cell],
                self.min_tokens,
                statistics=stats.buckets[component.stats_key],
                chunk_rows=stats.chunk_rows,
            )
            datasets[f"{supply.cell}/{LengthBucket.LONG}"] = CausalLmDataset(
                LengthBucketTokenSeqDataset(index, Pos.size, bucket=LengthBucket.LONG),
                Pos,
                eos_id=self.the_tokenizer.eos_token_id,
                block_cross_document_attention=self.block_cross_document_attention,
            )
        return datasets


def with_long_pool(
    data: LmDataConfig, *, min_tokens: int, pilot_rows: int, seq_len: int = LCE_65K.seq_len
) -> LongPoolDataConfig:
    """Restrict long sources for a fixed number of rows measured from the phase handoff."""
    if seq_len not in (LCE_65K.seq_len, LCE_262K.seq_len):
        raise ValueError("Long-pool training requires 65K or 262K rows")
    if min_tokens <= LONG_CONTEXT_THRESHOLD or pilot_rows <= 0:
        raise ValueError("Require a threshold above 65,536 tokens and a positive pilot length")
    if data.prior_context_phases or data.num_validation_sequences or data.max_train_batches:
        raise ValueError("Long-pool supply assumes a new cooldown stream with only simulated epoch slicing")
    if not data.block_cross_document_attention:
        raise ValueError("Long-pool training requires document boundaries")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return LongPoolDataConfig(**fields, min_tokens=min_tokens, pilot_rows=pilot_rows, seq_len=seq_len)


def long_pool_report(data: LongPoolDataConfig) -> LongPoolReport:
    """Plan exposure from length metadata without opening the token caches or reading documents."""
    guarded, counts = data.guarded_counts()
    share = data.pilot_rows / guarded
    ratio = 1.0
    if data.experiment_budget is not None and data.target_budget is not None:
        ratio = data.experiment_budget / data.target_budget
    cells = []
    for cell, component in data.components.items():
        required = counts.get(f"{cell}/{LengthBucket.LONG}", 0)
        draws = counts.get(cell, 0) + counts.get(f"{cell}/{LengthBucket.SHORT}", 0) + required
        control = candidate = 0
        if isinstance(component, LengthSkewDatasetComponent) and required:
            stats = load_bucket_length_stats(component.stats_path).buckets[component.stats_key]
            if data.min_tokens not in stats.tokens_above or data.min_tokens not in stats.chunk_tokens_above:
                raise ValueError(f"{cell} lacks per-chunk length statistics above {data.min_tokens} tokens")
            # Levanter drops incomplete rows before rounding the simulated slice down.
            control = int((stats.tokens_above[component.threshold] // data.seq_len) * ratio)
            candidate = int((stats.tokens_above[data.min_tokens] // data.seq_len) * ratio)
        cells.append(CellSupply(cell, draws * share, required * share, required, control, candidate))
    return LongPoolReport(
        seq_len=data.seq_len,
        min_tokens=data.min_tokens,
        pilot_rows=data.pilot_rows,
        guarded_rows=guarded,
        expected_long_rows=sum(row.expected_long_rows for row in cells),
        expected_replaced_rows=sum(row.expected_long_rows for row in cells if row.use_candidate),
        cells=cells,
    )
