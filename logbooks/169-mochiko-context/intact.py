# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replace a frozen set of fragmented 65K Harrier rows with one intact sequence per slot."""

import dataclasses
import hashlib
import io
from dataclasses import dataclass

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.data.text.length_bucket import LengthBucket
from levanter.store.cache import TreeCache
from rigging.filesystem.buckets import filesystem_for

SEQUENCE = 65_536


@dataclass(frozen=True)
class Archive:
    path: str
    sha256: str

    def read(self) -> bytes:
        fs, key = filesystem_for(self.path)
        blob = fs.cat_file(key)
        if hashlib.sha256(blob).hexdigest() != self.sha256:
            raise ValueError(f"Unexpected contents of {self.path}")
        return blob


@dataclass(frozen=True)
class IntactRows:
    slots: Archive
    replacement: Archive | None = None

    def table(self, *, eos: int, vocabulary: int) -> dict[bytes, np.ndarray]:
        """Key replacements by the original int32 token hash to survive prefetch and restarts."""
        with np.load(io.BytesIO(self.slots.read()), allow_pickle=False) as plan:
            keys = plan["hashes"]
            if keys.dtype != np.uint8 or keys.shape != (len(keys), 32) or len(keys) == 0:
                raise ValueError("Expected nonempty SHA-256 slot list")
            rows = plan["tokens"] if self.replacement is None else None
        if self.replacement is not None:
            with np.load(io.BytesIO(self.replacement.read()), allow_pickle=False) as source:
                rows = source["tokens"][: len(keys)]
        assert rows is not None
        if rows.dtype != np.int32 or rows.shape != (len(keys), SEQUENCE):
            raise ValueError(f"Expected one int32 row per slot, got {rows.shape} for {len(keys)}")
        if rows.min() < 0 or rows.max() >= vocabulary or (rows[:, :-1] == eos).any():
            raise ValueError("Out-of-vocabulary token or internal EOS in replacement")
        result = {key.tobytes(): row for key, row in zip(keys, rows, strict=True)}
        new_hashes = {hashlib.sha256(row).digest() for row in rows}
        if len(result) != len(keys) or len(new_hashes) != len(keys) or not new_hashes.isdisjoint(result):
            raise ValueError("Repeated slot or replacement row")
        return result


def replace_slot(row: GrugLmExample, *, table: dict[bytes, np.ndarray]) -> GrugLmExample:
    """Preserve the original loss mask and attention layout except for document boundaries."""
    replacement = table.get(hashlib.sha256(np.asarray(row.tokens, dtype=np.int32)).digest())
    if replacement is None:
        return row
    segment_ids = row.attn_mask.segment_ids
    if segment_ids is None or np.all(np.asarray(segment_ids[0]) == 0):
        raise ValueError("Selected a row without internal document boundaries")
    tokens = jax.device_put(replacement, row.tokens.sharding)
    ids = jax.device_put(np.zeros_like(replacement), segment_ids[0].sharding)
    return dataclasses.replace(row, tokens=tokens, attn_mask=row.attn_mask.with_segment_ids(ids))


@dataclass(frozen=True, kw_only=True)
class IntactDataConfig(LmDataConfig):
    """Map only the long streams after shuffling and epoch slicing."""

    intact: IntactRows

    def _train_sets_and_caches(
        self, Pos: Axis, *, initial_batch_size: int | None = None, key: PRNGKeyArray
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        tokenizer = self.the_tokenizer
        table = self.intact.table(eos=tokenizer.eos_token_id, vocabulary=len(tokenizer))
        return {
            name: ds.map(replace_slot, table=table) if name.endswith(f"/{LengthBucket.LONG}") else ds
            for name, ds in datasets.items()
        }, caches


def with_intact_rows(data: LmDataConfig, intact: IntactRows) -> IntactDataConfig:
    if not data.block_cross_document_attention:
        raise ValueError("The slot comparison requires explicit document boundaries")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return IntactDataConfig(**fields, intact=intact)
