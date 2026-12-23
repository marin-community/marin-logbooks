# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only in-region inventory for the r4 decontamination pass and the multilingual build.

Answers three questions from inside `cw-us-east-02a`, without bulk-listing or moving data:

1. do the decontamination item table and the encoder models exist under the bucket?
2. what does every cut cache the mix reads look like (shard count, measured tokens)?
3. what do the 18 ``finepdfs`` language caches look like (shard count, tokens on disk)?

Nothing is written except the job's own report under ``--output``. Run it as an Iris CPU job on
the region that holds the data; the Mac never reads the bucket.
"""

from __future__ import annotations

import argparse
import json

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.hero_data import MANIFEST_PREFIX, manifest_path
from experiments.lce_mix_natural.mix import MULTILINGUAL_SOURCES, cache_cases

PREFIX = "s3://marin-us-east-02a/marin"
ITEMS_RELATIVE = "datakit/decontam/items/aa-index-v4.1.1-v8+atlas-benchmark-references-v1+r1"
MODEL_NAMES = ("encoder-it16-s0", "encoder-it16-s1")
DECON_MODELS_RELATIVE = "datakit/decontam/models"


def _count(pattern: str) -> int:
    return sum(1 for _ in StoragePath(pattern).glob())


def _cache_dir(cache_dir: str) -> dict:
    shards = _count(prefix_join(cache_dir, "part-*-of-*"))
    stats_path = prefix_join(cache_dir, ".stats.json")
    stats = json.loads(StoragePath(stats_path).read_text()) if StoragePath(stats_path).exists() else None
    return {
        "exists": StoragePath(cache_dir).exists(),
        "shards": shards,
        "stats": stats,
    }


def _tokenized_source(source: str, paths: dict[str, str]) -> dict:
    relative = paths[f"tokenize.marin/{source}"]
    root = relative if "://" in relative else prefix_join(MANIFEST_PREFIX, relative)
    return {
        "root": root,
        "exists": StoragePath(root).exists(),
        "train_shards": _count(prefix_join(root, "train/*.parquet")),
    }


def _items() -> dict:
    root = prefix_join(PREFIX, ITEMS_RELATIVE)
    return {
        "root": root,
        "exists": StoragePath(root).exists(),
        "items_dir_exists": StoragePath(prefix_join(root, "items")).exists(),
        "item_files": _count(prefix_join(root, "items/*.parquet")),
    }


def _models() -> dict:
    return {
        name: {
            "path": prefix_join(prefix_join(PREFIX, DECON_MODELS_RELATIVE), name),
            "files": _count(prefix_join(prefix_join(prefix_join(PREFIX, DECON_MODELS_RELATIVE), name), "*")),
        }
        for name in MODEL_NAMES
    }


def _datakit_children() -> list[str]:
    root = prefix_join(PREFIX, "datakit")
    if not StoragePath(root).exists():
        return []
    return sorted(str(entry).rstrip("/").rsplit("/", 1)[-1] for entry in StoragePath(root).ls())


def probe() -> dict:
    configure_coreweave_s3()
    paths = json.loads(manifest_path().read_text())
    cuts = cache_cases(paths)
    by_cache: dict[str, list[str]] = {}
    for key, cache_dir in sorted(cuts.items()):
        by_cache.setdefault(cache_dir, []).append(key)
    return {
        "prefix": PREFIX,
        "items": _items(),
        "models": _models(),
        "datakit_children": _datakit_children(),
        "caches": {cache_dir: {"cuts": keys, **_cache_dir(cache_dir)} for cache_dir, keys in by_cache.items()},
        "multilingual": {source: _tokenized_source(source, paths) for source in MULTILINGUAL_SOURCES},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    report = probe()
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        StoragePath(args.output).mkdirs()
        StoragePath(prefix_join(args.output, "probe.json")).write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
