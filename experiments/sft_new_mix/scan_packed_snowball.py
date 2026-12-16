# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the #13160 contamination scan over Phase 1 n31623 and Phase 3 pooled-nmax caches."""

import argparse
import collections
import json
import logging

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.sft_new_mix.scan_sft_stores import (
    all_chunks,
    collect,
    read_manifest_stores,
    scan_chunks,
    write_drop_list,
)

logger = logging.getLogger(__name__)

PHASE1_TOKENIZED_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/sftscale134/tokenized"
PHASE3_POOLED_NMAX = "s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/subsets/pooled/nmax/tokenized"
TOKENIZER = "s3://marin-rno2a/marin/experiments/sftscale134/inputs-v1/tokenizer"
DEFAULT_INDEX = "s3://marin-us-east-02a/marin/analysis/contam_report/sft_1005_update_2026_12_08/index.npz"
DEFAULT_REFERENCE = "s3://marin-us-east-02a/marin/analysis/contam_report/sft_full_ab_step400407/reference.parquet"
DEFAULT_OUTPUT_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/contam-scan"


def resolve_phase1_n31623(tokenized_root: str) -> str:
    """Locate the single Phase 1 n31623 tokenized cache directory (handling ArtifactStep version subdirs)."""
    matches = sorted(
        str(p)
        for p in StoragePath(tokenized_root).ls()
        if StoragePath(str(p)).name == "31623" or StoragePath(str(p)).name.startswith("31623_")
    )
    candidates: list[str] = []
    for m in matches:
        if StoragePath(prefix_join(m, "train")).exists():
            candidates.append(m)
        else:
            for child in sorted(StoragePath(m).ls(), key=str):
                if StoragePath(prefix_join(str(child), "train")).exists():
                    candidates.append(str(child))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected 1 valid Phase 1 n31623 cache under {tokenized_root}, found {candidates} (all={matches})"
        )
    return candidates[0]


def build_manifest(phase1_cache: str, phase3_cache: str, tokenizer: str) -> dict:
    """Build a 10/05-format store manifest for the two #134 caches."""
    return {
        "stores": {
            "phase1-n31623": {
                "cache_path": phase1_cache,
                "max_length": 262144,
                "packed_sequences": 0,
                "tokenizer": tokenizer,
            },
            "phase3-pooled-nmax": {
                "cache_path": phase3_cache,
                "max_length": 262144,
                "packed_sequences": 0,
                "tokenizer": tokenizer,
            },
        }
    }


def summarize_drop_list(drop_list_path: str) -> dict:
    """Summarize verified contamination counts per store and per benchmark."""
    with StoragePath(drop_list_path).open("rb") as stream:
        table = pq.read_table(stream, columns=["store", "shard", "row", "eval"])
    rows_by_store: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
    rows_by_store_eval: dict[str, dict[str, set[tuple[str, int]]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    pairs_by_store_eval: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for store, shard, row, eval_name in zip(
        table["store"].to_pylist(),
        table["shard"].to_pylist(),
        table["row"].to_pylist(),
        table["eval"].to_pylist(),
        strict=True,
    ):
        key = (shard, row)
        rows_by_store[store].add(key)
        rows_by_store_eval[store][eval_name].add(key)
        pairs_by_store_eval[store][eval_name] += 1

    summary = {}
    for store in ("phase1-n31623", "phase3-pooled-nmax"):
        per_eval = {
            ev: {"distinct_rows": len(rows_by_store_eval[store][ev]), "pairs": pairs_by_store_eval[store][ev]}
            for ev in sorted(rows_by_store_eval[store])
        }
        summary[store] = {"total_distinct_rows": len(rows_by_store[store]), "by_eval": per_eval}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-tokenized-root", default=PHASE1_TOKENIZED_ROOT)
    parser.add_argument("--phase3-cache", default=PHASE3_POOLED_NMAX)
    parser.add_argument("--tokenizer", default=TOKENIZER)
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--worker-ram", default="8g")
    args = parser.parse_args()

    configure_logging(logging.INFO)
    configure_coreweave_s3()

    phase1_cache = resolve_phase1_n31623(args.phase1_tokenized_root)
    logger.info("Phase 1 n31623 cache: %s", phase1_cache)
    logger.info("Phase 3 pooled-nmax cache: %s", args.phase3_cache)

    manifest_path = prefix_join(args.output_root, "manifest.json")
    manifest = build_manifest(phase1_cache, args.phase3_cache, args.tokenizer)
    StoragePath(manifest_path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    stores = read_manifest_stores(manifest_path)
    chunks = all_chunks(stores)
    logger.info("Scanning %d stores across %d chunks", len(stores), len(chunks))

    chunks_dir = prefix_join(args.output_root, "chunks")
    collected_dir = prefix_join(args.output_root, "collected")
    drop_list_path = prefix_join(args.output_root, "drop_list.parquet")

    scan_chunks(chunks, args.index, args.tokenizer, chunks_dir, args.workers, args.worker_ram)
    collect(chunks, chunks_dir, collected_dir)
    write_drop_list(collected_dir, args.reference, stores, None, drop_list_path)

    summary = summarize_drop_list(drop_list_path)
    summary_path = prefix_join(args.output_root, "summary.json")
    StoragePath(summary_path).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
