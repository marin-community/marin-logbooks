# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze alternating screened 65K Longmino and cross-repository rows on a same-region CPU worker."""

import argparse
import asyncio
import hashlib
import io
import json
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from itertools import zip_longest

import numpy as np
from levanter.store.cache import TreeCache
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .adapter_rows import SEQUENCE
from .corpus import TOKENIZER_REVISION
from .pool_audit import Anchors, panel_anchors
from .train import PUBLISHED_PREFIX

# experiments/lce_mix_natural/mix.py at ee20bbb0b5d1800dd3a5a9e4d944af995180487f.
LONGMINO = f"{PUBLISHED_PREFIX}/dolma3_longmino_marin/64k-128k/2026.12.19/train"
CROSSREPO = f"{PUBLISHED_PREFIX}/lcemix/caches/crossrepo/prod_v1_topup@2026.12.22/train"
PRIVATE = f"{PUBLISHED_PREFIX}/experiments/cg169/adapters/"
BLOCK_ROWS = 16
FIELD = "input_ids"


def _blocks(cache: TreeCache, rng: np.random.Generator) -> Iterator[tuple[int, int, int]]:
    """Visit disjoint contiguous blocks, taking one per nonempty shard each shuffled round."""
    ledger = cache.ledger
    sizes = [ledger.shard_rows[name] for name in ledger.finished_shards]
    ends = np.cumsum(sizes)
    orders = [rng.permutation(np.arange(end - size, end, BLOCK_ROWS)) for end, size in zip(ends, sizes, strict=True)]
    for starts in zip_longest(*orders):
        for shard in rng.permutation(len(starts)):
            start = starts[shard]
            if start is not None:
                yield int(shard), int(start), min(int(start) + BLOCK_ROWS, int(ends[shard]))


async def _candidates(
    cache: TreeCache, rng: np.random.Generator, counts: Counter[str]
) -> AsyncIterator[tuple[int, int, np.ndarray]]:
    """Read offsets first, then one contiguous token range per block with eligible records."""
    for shard, start, stop in _blocks(cache, rng):
        offsets = await cache.flat_field_document_offsets(FIELD, start, stop)
        lengths = np.diff(offsets)
        counts["blocks"] += 1
        counts["length_checked"] += len(lengths)
        counts["too_short"] += int((lengths <= SEQUENCE).sum())
        counts["too_long"] += int((lengths > 2 * SEQUENCE).sum())
        eligible = np.flatnonzero((lengths > SEQUENCE) & (lengths <= 2 * SEQUENCE))
        if not len(eligible):
            continue
        first = int(offsets[eligible[0]])
        size = int(offsets[eligible[-1] + 1]) - first
        (tokens,) = await cache.get_flat_field_batch(FIELD, [first], size)
        if tokens.shape != (size,) or not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError(f"Invalid {FIELD} array at {cache.cache_dir}, expected {size} integer tokens")
        counts["tokens_read"] += size
        for index in eligible:
            yield shard, start + int(index), tokens[offsets[index] - first : offsets[index + 1] - first]


async def natural_rows(
    longmino: TreeCache, crossrepo: TreeCache, anchors: Anchors, *, rows: int, seed: int, eos_id: int, vocab_size: int
) -> tuple[np.ndarray, dict]:
    """Sample each record at most once. Screen whole records and deduplicate both records and crops across sources."""
    if rows <= 0 or rows % 2:
        raise ValueError("An equal mixture needs a positive even row count")
    if not 0 <= eos_id < vocab_size:
        raise ValueError("Expected EOS in the model vocabulary")
    output = np.empty((rows, SEQUENCE), dtype=np.int32)
    records, crops = set(), set()
    sources = []
    for arm, cache in enumerate((longmino, crossrepo)):
        rng = np.random.default_rng((seed, arm))
        # Scatter each block across the run while preserving 1:1 alternation even for short training prefixes.
        slots = rng.permutation(rows // 2) * 2 + arm
        selected_shards = Counter()
        selection = hashlib.sha256()
        counts = Counter(
            checked=0, invalid_id=0, internal_eos=0, duplicate_record=0, overlap=0, duplicate_crop=0, selected=0
        )
        async for shard, index, document in _candidates(cache, rng, counts):
            counts["checked"] += 1
            if document.min() < 0 or document.max() >= vocab_size:
                counts["invalid_id"] += 1
                continue
            if np.any(document[:-1] == eos_id):
                counts["internal_eos"] += 1
                continue
            # Both published sources store int64. Narrow only after validating every token.
            document = document.astype(np.int32, copy=False)
            record = hashlib.sha256(document).digest()
            if record in records:
                counts["duplicate_record"] += 1
                continue
            records.add(record)
            if anchors.matches(document):
                counts["overlap"] += 1
                continue
            start = int(rng.integers(len(document) - SEQUENCE + 1))
            row = document[start : start + SEQUENCE]
            digest = hashlib.sha256(row).digest()
            if digest in crops:
                counts["duplicate_crop"] += 1
                continue
            crops.add(digest)
            slot = slots[counts["selected"]]
            output[slot] = row
            selection.update(f"{slot},{index},{start}\n".encode())
            selected_shards[shard] += 1
            counts["selected"] += 1
            if counts["selected"] == len(slots):
                break
        else:
            raise ValueError(f"Insufficient distinct records in {cache.cache_dir} for {len(slots)} rows: {counts}")
        sources.append(
            dict(
                counts,
                cache=cache.cache_dir,
                cache_rows=cache.flat_field_num_rows(FIELD),
                cache_tokens=cache.flat_field_length(FIELD),
                shards=len(cache.ledger.finished_shards),
                selected_shards=len(selected_shards),
                largest_shard_contribution=max(selected_shards.values()),
                selection_sha256=selection.hexdigest(),
            )
        )
    return output, dict(
        seed=seed,
        rows=rows,
        sequence=SEQUENCE,
        block_rows=BLOCK_ROWS,
        eos_id=eos_id,
        vocab_size=vocab_size,
        sources=sources,
        tokens_sha256=hashlib.sha256(output).hexdigest(),
    )


def pack_rows(tokens: np.ndarray) -> bytes:
    """Keep the training input separate from the provenance and screening report."""
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, tokens=tokens)
        return buffer.getvalue()


def _validate_paths(out: str, corpus: list[str]) -> None:
    relative = out.removeprefix(PRIVATE)
    if relative == out or not relative.endswith(".npz") or any(part in ("", ".", "..") for part in relative.split("/")):
        raise ValueError("Training rows must be a private experiment .npz")
    if any("://" in path and not path.startswith(PUBLISHED_PREFIX + "/") for path in corpus):
        raise ValueError("Expected local or same-region screening panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    args = parser.parse_args()
    _validate_paths(args.out, args.corpus)
    configure_coreweave_s3()
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    anchors = panel_anchors(tokenizer, args.corpus)
    if not anchors.spans:
        raise ValueError("No screening anchors in the supplied panels")
    exemplar = {FIELD: np.empty(0, dtype=np.int64)}
    tokens, manifest = asyncio.run(
        natural_rows(
            TreeCache.load(LONGMINO, exemplar),
            TreeCache.load(CROSSREPO, exemplar),
            anchors,
            rows=args.rows,
            seed=args.seed,
            eos_id=tokenizer.eos_token_id,
            vocab_size=len(tokenizer),
        )
    )
    blob = pack_rows(tokens)
    fs.pipe_file(key, blob)
    manifest.update(
        tokenizer_revision=TOKENIZER_REVISION,
        anchors=len(anchors.spans),
        anchors_sha256=hashlib.sha256(b"".join(sorted(anchors.spans))).hexdigest(),
        rows_sha256=hashlib.sha256(blob).hexdigest(),
    )
    print(json.dumps(manifest, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
