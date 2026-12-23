# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json

import numpy as np
import pytest
from levanter.store.cache import CACHE_LAYOUT_SHARDED, CacheLedger, SerialCacheWriter, TreeCache

from .natural_rows import BLOCK_ROWS, PRIVATE, SEQUENCE, _blocks, _validate_paths, natural_rows, pack_rows
from .pool_audit import Anchors

EOS = 128_001
VOCAB_SIZE = 128_256


def _cache(root, shards: list[list[np.ndarray]]) -> TreeCache:
    """Write tiny local shards and construct their aggregate ledger without a distributed consolidation job."""
    exemplar = {"input_ids": np.empty(0, dtype=shards[0][0].dtype)}
    rows, fields = {}, {}
    for i, documents in enumerate(shards):
        shard = f"part-{i:05d}"
        with SerialCacheWriter(str(root / shard), exemplar) as writer:
            writer.write_batch([{"input_ids": doc} for doc in documents])
        rows[shard] = len(documents)
        fields[shard] = {"input_ids": sum(map(len, documents))}
    ledger = CacheLedger(
        total_num_rows=sum(rows.values()),
        shard_rows=rows,
        is_finished=True,
        finished_shards=list(rows),
        field_counts={"input_ids": sum(f["input_ids"] for f in fields.values())},
        field_counts_by_shard=fields,
        layout=CACHE_LAYOUT_SHARDED,
    )
    return TreeCache.load_from_ledger(str(root), exemplar, ledger)


@pytest.mark.asyncio
async def test_crops_preserve_content_alternate_sources_and_reproduce_the_manifest(tmp_path):
    ramp = np.arange(SEQUENCE + 512, dtype=np.int32) % 1000
    left, right = [
        _cache(tmp_path / str(arm), [[ramp.astype(dtype) + arm * 10_000 + i * 1000] for i in range(5)])
        for arm, dtype in enumerate([np.int32, np.int64])
    ]

    async def sample(seed):
        return await natural_rows(left, right, Anchors(), rows=8, seed=seed, eos_id=EOS, vocab_size=VOCAB_SIZE)

    tokens, report = await sample(91)
    repeated, second_report = await sample(91)
    other, _ = await sample(11)
    assert tokens.dtype == np.int32 and tokens.shape == (8, SEQUENCE)
    np.testing.assert_array_equal(tokens, repeated)
    assert report == second_report
    assert not np.array_equal(tokens, other)
    blob = pack_rows(tokens)
    assert blob == pack_rows(repeated)
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        assert archive.files == ["tokens"]
        np.testing.assert_array_equal(archive["tokens"], tokens, strict=True)
    assert json.loads(json.dumps(report))["tokens_sha256"] == hashlib.sha256(tokens.tobytes()).hexdigest()
    for i, row in enumerate(tokens):
        assert row[0] // 10_000 == i % 2
        start = row[0] % 1000
        assert 0 <= start <= 512
        np.testing.assert_array_equal(row, ramp[start : start + SEQUENCE] + row[0] - start)
    assert len(set(tokens[:, 0] // 1000)) == 8
    assert [source["selected_shards"] for source in report["sources"]] == [4, 4]


@pytest.mark.asyncio
async def test_rejects_bad_records_and_duplicate_crops_including_across_sources(tmp_path):
    def constant(value, length=SEQUENCE + 1):
        return np.full(length, value, dtype=np.int32)

    anchors = Anchors()
    anchor = np.arange(64, dtype=np.int32) + 100
    anchors.add("book", "example", anchor)
    hit = constant(101, 2 * SEQUENCE)
    hit[: len(anchor)] = anchor
    terminal = constant(12, 2 * SEQUENCE)
    terminal[-1] = EOS
    internal = constant(15)
    internal[-2] = EOS
    left = _cache(
        tmp_path / "left",
        [
            [
                constant(20, SEQUENCE),
                constant(21, 2 * SEQUENCE + 1),
                constant(-1),
                constant(VOCAB_SIZE),
                internal,
                hit,
                constant(11),
                terminal,
            ]
        ],
    )
    right = _cache(tmp_path / "right", [[constant(11), constant(11, SEQUENCE + 2), constant(13), constant(14)]])
    tokens, report = await natural_rows(left, right, anchors, rows=4, seed=55, eos_id=EOS, vocab_size=VOCAB_SIZE)
    assert sorted(tokens[::2, 0]) == [11, 12]
    assert sorted(tokens[1::2, 0]) == [13, 14]
    assert not np.any(tokens[:, :-1] == EOS)
    first, second = report["sources"]
    assert first["too_short"] == first["too_long"] == first["internal_eos"] == first["overlap"] == 1
    assert first["invalid_id"] == 2
    assert second["duplicate_record"] == second["duplicate_crop"] == 1
    with pytest.raises(ValueError, match="Insufficient distinct"):
        await natural_rows(left, right, anchors, rows=6, seed=55, eos_id=EOS, vocab_size=VOCAB_SIZE)


def test_blocks_cover_uneven_shards_without_replacement(tmp_path):
    short = np.arange(10, dtype=np.int32)
    sizes = [BLOCK_ROWS + 1, 1, 3 * BLOCK_ROWS]
    cache = _cache(tmp_path / "cache", [[short] * size for size in sizes])
    blocks = list(_blocks(cache, np.random.default_rng(1)))
    assert {shard for shard, _, _ in blocks[:3]} == {0, 1, 2}
    assert sorted(i for _, start, stop in blocks for i in range(start, stop)) == list(range(sum(sizes)))


def test_rows_remain_in_the_private_region():
    _validate_paths(PRIVATE + "rows.npz", ["local-panel.gz"])
    for out in ("rows.npz", PRIVATE + "../rows.npz", "s3://public/rows.npz"):
        with pytest.raises(ValueError, match="private"):
            _validate_paths(out, ["local-panel.gz"])
    with pytest.raises(ValueError, match="same-region"):
        _validate_paths(PRIVATE + "rows.npz", ["gs://elsewhere/panel.gz"])
