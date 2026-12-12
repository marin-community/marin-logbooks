# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repack pre-packed final-turn SFT caches at a shorter context, for the H100 ladder SFT.

Mochi's MRCR/ACC ablation (marin#12772, ``v4e``) trained 4,049 chat rows as 519 sequences of 262,144 tokens
with loss only on each row's final assistant message (``FinalTurnCache`` of marin#13091). The ladder trains
at 65,536 tokens, so this splits those sequences back into their documents at ``<|end_of_text|>`` and packs
the documents first-fit decreasing at the ladder context, keeping the per-token loss weights. The output is
one Levanter cache with ``input_ids`` and ``loss_weights`` rows of exactly ``seq_len`` tokens, padded with
``<|end_of_text|>`` at weight 0, and a ``record.json`` with its counts.

A document longer than ``seq_len`` cannot be trained whole. ``Overlong.KEEP_TAIL`` keeps its last
``seq_len`` tokens, which hold the supervised reply and the context nearest to it; ``Overlong.DROP`` leaves
the document out.
"""

import argparse
import dataclasses
import json
import logging
from collections.abc import Iterator, Sequence
from enum import StrEnum

import numpy as np
from levanter.store.cache import TreeCache, write_levanter_cache
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

logger = logging.getLogger(__name__)

INPUT_IDS_KEY = "input_ids"
LOSS_WEIGHTS_KEY = "loss_weights"
CACHE_DIR = "train"
RECORD_FILE = "record.json"
EOS_ID = 128001
# The document cap of the source caches (marin#13091).
MAX_DOCS = 256
EXEMPLAR = {INPUT_IDS_KEY: np.zeros(0, dtype=np.int32), LOSS_WEIGHTS_KEY: np.zeros(0, dtype=np.float32)}
# The v4e caches built from the pinned dataset by marin#13091: Pillar 2 (MRCR real traces), Pillar 3 (ACC search).
V4E_SOURCES = (
    "s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/v4e/pillar2/2026.12.08/train",
    "s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/v4e/pillar3/2026.12.08/train",
)


class Overlong(StrEnum):
    KEEP_TAIL = "keep-tail"
    DROP = "drop"


@dataclasses.dataclass(frozen=True)
class Document:
    input_ids: np.ndarray
    loss_weights: np.ndarray


@dataclasses.dataclass(frozen=True)
class RepackRecord:
    """Counts of a repacked cache; ``path`` holds the Levanter cache under ``train``."""

    path: str
    sources: tuple[str, ...]
    max_length: int
    packed_sequences: int
    documents: int
    tokens: int
    supervised_tokens: int
    source_documents: int
    source_tokens: int
    source_supervised_tokens: int
    overlong_documents: int
    overlong_policy: str


def split_documents(input_ids: np.ndarray, loss_weights: np.ndarray, eos_id: int) -> list[Document]:
    """Split one packed sequence into its documents, each ending in ``eos_id``; padding is dropped."""
    documents = []
    start = 0
    for end in np.flatnonzero(input_ids == eos_id) + 1:
        if end - start > 1:
            documents.append(Document(input_ids[start:end], loss_weights[start:end]))
        elif loss_weights[start] != 0:
            raise ValueError("a padding token carries loss weight")
        start = end
    if start != len(input_ids):
        raise ValueError("a packed sequence must end at a document boundary")
    return documents


def fit_documents(documents: Sequence[Document], seq_len: int, overlong: Overlong) -> tuple[list[Document], int]:
    """Apply the overlong policy; returns the documents that fit and the number that were too long."""
    fitted = []
    too_long = 0
    for document in documents:
        if len(document.input_ids) <= seq_len:
            fitted.append(document)
            continue
        too_long += 1
        if overlong == Overlong.KEEP_TAIL:
            fitted.append(Document(document.input_ids[-seq_len:], document.loss_weights[-seq_len:]))
    return fitted, too_long


def pack_first_fit_decreasing(lengths: Sequence[int], *, seq_len: int, max_docs: int) -> list[list[int]]:
    """Group document indices into bins of at most ``seq_len`` tokens and ``max_docs`` documents.

    Documents are placed longest first (ties in input order) into the first bin with room. Each bin lists
    its documents in input order. Same rule as the source caches' builder.
    """
    used: list[int] = []
    bins: list[list[int]] = []
    for index in sorted(range(len(lengths)), key=lambda k: -lengths[k]):
        length = lengths[index]
        if length > seq_len:
            raise ValueError(f"document {index} has {length} tokens, more than seq_len {seq_len}")
        for k, members in enumerate(bins):
            if used[k] + length <= seq_len and len(members) < max_docs:
                used[k] += length
                members.append(index)
                break
        else:
            used.append(length)
            bins.append([index])
    return [sorted(members) for members in bins]


def packed_sequence(documents: Sequence[Document], *, seq_len: int, eos_id: int) -> dict[str, np.ndarray]:
    """Concatenate ``documents`` and pad to ``seq_len`` with ``eos_id`` at weight 0."""
    input_ids = np.full(seq_len, eos_id, dtype=np.int32)
    loss_weights = np.zeros(seq_len, dtype=np.float32)
    position = 0
    for document in documents:
        end = position + len(document.input_ids)
        input_ids[position:end] = document.input_ids
        loss_weights[position:end] = document.loss_weights
        position = end
    return {INPUT_IDS_KEY: input_ids, LOSS_WEIGHTS_KEY: loss_weights}


def read_documents(cache_path: str, eos_id: int) -> list[Document]:
    cache = TreeCache.load(cache_path, EXEMPLAR)
    documents = []
    for row in cache:
        documents.extend(split_documents(np.asarray(row[INPUT_IDS_KEY]), np.asarray(row[LOSS_WEIGHTS_KEY]), eos_id))
    return documents


def repack(sources: Sequence[str], output_path: str, *, seq_len: int, overlong: Overlong) -> RepackRecord:
    source_documents = [document for source in sources for document in read_documents(source, EOS_ID)]
    documents, too_long = fit_documents(source_documents, seq_len, overlong)
    if any(not document.loss_weights[:-1].any() for document in documents):
        raise ValueError("a repacked document has no supervised position")
    bins = pack_first_fit_decreasing([len(d.input_ids) for d in documents], seq_len=seq_len, max_docs=MAX_DOCS)

    def sequences() -> Iterator[dict[str, np.ndarray]]:
        for members in bins:
            yield packed_sequence([documents[k] for k in members], seq_len=seq_len, eos_id=EOS_ID)

    metadata = {"loss": "final_assistant_only", "seq_len": seq_len, "max_docs": MAX_DOCS, "eos_id": EOS_ID}
    written = write_levanter_cache(
        sequences(), prefix_join(output_path, CACHE_DIR), metadata=metadata, batch_size=32, max_pending_batches=2
    )
    if written["count"] != len(bins):
        raise RuntimeError(f"wrote {written['count']} sequences, expected {len(bins)}")
    record = RepackRecord(
        path=output_path,
        sources=tuple(sources),
        max_length=seq_len,
        packed_sequences=len(bins),
        documents=len(documents),
        tokens=sum(len(d.input_ids) for d in documents),
        supervised_tokens=int(sum(d.loss_weights.sum() for d in documents)),
        source_documents=len(source_documents),
        source_tokens=sum(len(d.input_ids) for d in source_documents),
        source_supervised_tokens=int(sum(d.loss_weights.sum() for d in source_documents)),
        overlong_documents=too_long,
        overlong_policy=overlong.value,
    )
    StoragePath(prefix_join(output_path, RECORD_FILE)).write_text(json.dumps(dataclasses.asdict(record), indent=2))
    logger.info("Repacked final-turn cache: %s", json.dumps(dataclasses.asdict(record)))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", default=[], help="Source cache; default: the v4e caches.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--overlong", type=Overlong, choices=list(Overlong), required=True)
    args = parser.parse_args()
    repack(args.source or V4E_SOURCES, args.output, seq_len=args.seq_len, overlong=args.overlong)


if __name__ == "__main__":
    configure_logging(logging.INFO)
    main()
