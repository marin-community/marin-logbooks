# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit a prepared task cache against every raw input and its independently pinned manifest."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.mochi_levanter.rollout_selection import MIXED, SINGLE
from experiments.post_training.task_sets import canonical_sha256


def check(launches: list[Path], key: str):
    assert re.fullmatch("[a-f0-9]{64}", key)
    configs = [json.loads(p.read_bytes())["config"] for p in launches]
    config = configs[0]
    (src,) = config["inputs"]["train_data"]
    path = config["artifacts"]["prepared_task_cache_dir"]
    limit = config["skyrl"]["trainer"]["max_prompt_length"]
    for other in configs:
        assert other["inputs"] == config["inputs"]
        assert other["artifacts"]["prepared_task_cache_dir"] == path
        assert other["skyrl"]["trainer"]["max_prompt_length"] == limit
        local = src["local_path"] + "/train.parquet"
        assert other["skyrl"]["data"]["train_data"] == [local]
        assert other["skyrl"]["runtime"]["input_artifacts"][local] == [src["uri"] + "/train.parquet", src["identity"]]
    name, version, digest = SINGLE if "single-no-goedel" in src["uri"] else MIXED
    assert src["uri"].endswith("/" + name + "/" + version)
    directory = StoragePath(src["uri"])
    with (directory / "task_manifest.parquet").open("rb") as stream:
        rows = pq.ParquetFile(stream).read().to_pylist()
    assert canonical_sha256({"tasks": sorted(rows, key=lambda r: r["task_id"])}) == digest
    mapping = {r["task_id"]: (r["task_digest"], r["family"]) for r in rows}
    assert len(mapping) == len(rows) and all(r["family"] != "goedel" for r in rows)
    del rows
    ordered = []
    with (directory / "train.parquet").open("rb") as stream:
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=2048, columns=["task_spec", "family"]):
            for raw, family in zip(*[c.to_pylist() for c in batch.columns], strict=True):
                row = json.loads(raw)
                task = row["id"]
                row_digest = canonical_sha256(row)
                assert mapping[task] == (row_digest, family)
                ordered.append((row_digest, family))
    assert len(ordered) == len(mapping) == len(set(ordered))
    cache_path = StoragePath(path) / (key + ".parquet")
    fs, filename = filesystem_for(str(cache_path))
    info = fs.info(filename)
    with cache_path.open("rb") as stream:
        p = pq.ParquetFile(stream, page_checksum_verification=True)
        assert (
            p.metadata.num_rows == len(ordered) and p.schema_arrow.metadata[b"skyrl.prepared_task_key"].decode() == key
        )
        counts = Counter()
        lengths = []
        for batch in p.iter_batches(
            columns=["family", "task_evaluation_identity", "_prompt_token_count"], batch_size=2048
        ):
            for family, raw, length in zip(*[c.to_pylist() for c in batch.columns], strict=True):
                row = json.loads(raw)
                assert row["panel_name"] == name.rsplit("/", 1)[-1] and row["panel_version"] == version
                assert (
                    family == row["strata"]["family"]
                    and ordered[len(lengths)] == (row["task_digest"], family)
                    and length > 0
                )
                counts[family] += 1
                lengths.append(length)
    assert len(lengths) == len(ordered) and max(lengths) <= limit
    return dict(
        manifest_sha256=digest,
        cache_key=key,
        size=info["size"],
        source_order_sha256=canonical_sha256(ordered),
        rows=len(lengths),
        families=counts,
        max_prompt_tokens=max(lengths),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True, help="SHA-256 in each child's Prepared task cache log")
    parser.add_argument("launches", type=Path, nargs="+")
    args = parser.parse_args()
    configure_coreweave_s3()
    print(json.dumps(check(args.launches, args.key), sort_keys=True, indent=2))
