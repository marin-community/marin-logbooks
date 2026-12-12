# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import DatasetComponent, LengthSkewDatasetComponent, LmDataConfig
from levanter.data.text.length_bucket import (
    DOCUMENT_CHUNK_ROWS,
    LENGTH_STATS_FILE,
    BucketLengthStats,
    DocumentLengthStats,
    LengthBucket,
    LengthBucketIndex,
    LengthBucketTokenSeqDataset,
    document_length_stats,
)
from levanter.store.cache import TreeCache, consolidate_shard_cache_ledgers, write_levanter_cache


@dataclass(frozen=True)
class SourceCache:
    cache: TreeCache[dict]
    docs: list[np.ndarray]
    path: Path


@pytest.fixture(params=["consolidated", "sharded"])
def source_cache(tmp_path, request):
    lengths = [4, 9, 5, 20, 0, 4, 11, 5]
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    docs = [np.arange(start, stop, dtype=np.int32) for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    path = tmp_path / "cache"
    exemplar = {"input_ids": np.empty(0, dtype=np.int32)}
    if request.param == "consolidated":
        write_levanter_cache([{"input_ids": doc} for doc in docs], str(path), metadata={})
    else:
        shard_paths = []
        for shard, shard_docs in enumerate((docs[:4], docs[4:])):
            shard_path = str(path / f"shard-{shard}")
            write_levanter_cache([{"input_ids": doc} for doc in shard_docs], shard_path, metadata={})
            shard_paths.append(shard_path)
        consolidate_shard_cache_ledgers(shard_paths, str(path), exemplar)
    return SourceCache(TreeCache.load(str(path), exemplar), docs, path)


@pytest.mark.asyncio
async def test_virtual_reads_match_document_filtering_without_cache_writes(source_cache):
    cache, docs, path = source_cache.cache, source_cache.docs, source_cache.path
    before = {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}
    stats = await document_length_stats(cache, thresholds=(5, 9, 20), chunk_rows=3)
    assert stats.tokens_above == {5: 40, 9: 31, 20: 0}
    index = LengthBucketIndex(cache, 5, statistics=stats, chunk_rows=3)
    for bucket, seq_len, indices in (
        (LengthBucket.SHORT, 6, [2, 0, 2, 1]),
        (LengthBucket.LONG, 10, [3, 0, 2, 1]),
    ):
        expected = np.concatenate([doc for doc in docs if (len(doc) > 5) == (bucket == LengthBucket.LONG)])
        dataset = LengthBucketTokenSeqDataset(index, seq_len, bucket=bucket)
        assert await dataset.async_len() == len(expected) // seq_len
        rows = await dataset.get_batch(indices)
        for row, sequence in zip(rows, indices, strict=True):
            np.testing.assert_array_equal(row["input_ids"], expected[sequence * seq_len : (sequence + 1) * seq_len])
    after = {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}
    assert after == before


@pytest.mark.asyncio
async def test_stale_chunk_statistics_fail_on_read(source_cache):
    cache = source_cache.cache
    stats = await document_length_stats(cache, thresholds=(5,), chunk_rows=3)
    stale = stats.model_copy(update={"chunk_tokens_above": {5: [10, 19, 11]}})
    index = LengthBucketIndex(cache, 5, statistics=stale, chunk_rows=3)
    dataset = LengthBucketTokenSeqDataset(index, 6, bucket=LengthBucket.SHORT)

    with pytest.raises(ValueError, match="disagree with document offsets"):
        await dataset.get_batch([0])


def _length_skew_config(tmp_path: Path, weights: dict[str, float]) -> LmDataConfig:
    stats = BucketLengthStats(
        chunk_rows=DOCUMENT_CHUNK_ROWS,
        buckets={
            "replay": DocumentLengthStats(
                num_documents=10,
                total_tokens=1_000,
                tokens_above={16: 330},
                chunk_total_tokens=[1_000],
                chunk_tokens_above={16: [330]},
            )
        },
    )
    (tmp_path / LENGTH_STATS_FILE).write_text(stats.model_dump_json())
    replay = LengthSkewDatasetComponent(
        child=DatasetComponent(cache_dir=str(tmp_path / "replay")),
        threshold=16,
        long_weight=1.0,
        stats_path=str(tmp_path),
        stats_key="replay",
    )
    return LmDataConfig(
        components={"replay": replay, "sft": DatasetComponent(cache_dir=str(tmp_path / "sft"))},
        train_weights=weights,
        tokenizer="passthrough",
    )


def _block_counts(weights: dict[str, float], block_size: int) -> dict[str, int]:
    datasets = {name: ListAsyncDataset(list(range(block_size))) for name in weights}
    mixture = MixtureDataset(datasets, weights, block_size, key=0)
    counts = np.bincount(mixture._get_block(0) >> 16, minlength=len(mixture.dataset_index))
    return dict(zip(mixture.dataset_index, counts.tolist(), strict=True))


def test_bucket_weights_draw_exact_counts_where_component_weights_lose_replay(tmp_path):
    by_name = _length_skew_config(tmp_path, {"replay": 13 / 64, "sft": 51 / 64})._training_weights(16)
    by_name_counts = _block_counts(by_name, 64)
    assert by_name_counts["replay/short"] + by_name_counts["replay/long"] < 13

    by_bucket = _length_skew_config(
        tmp_path, {"replay/short": 9 / 64, "replay/long": 4 / 64, "sft": 51 / 64}
    )._training_weights(16)
    assert _block_counts(by_bucket, 64) == {"replay/short": 9, "replay/long": 4, "sft": 51}


def test_length_skew_component_cannot_be_weighted_by_name_and_bucket(tmp_path):
    with pytest.raises(ValueError, match="both by name and by bucket"):
        _length_skew_config(tmp_path, {"replay": 0.1, "replay/long": 0.1, "sft": 0.8})
