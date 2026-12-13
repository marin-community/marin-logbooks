# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage and inventory the non-AAI DeepSeek Synthetic splits in Reno."""

import json
import logging
from collections import Counter

import pyarrow.parquet as pq
from marin.datakit.download.huggingface import DownloadConfig
from phase2_inputs import stage
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

REPO = "ricdomolm/deepseek-synthetic"
REVISION = "68135eb233746d430197a9cc2da295a4e4409857"
ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1"

# The data card explicitly designates these as the seven additional, non-AAI splits.
# Values are the published shard, row and distinct trajectory counts.
SPLITS = {
    "deepswe": (3, 14_422, 6_177),
    "swebench_pro": (2, 6_879, 4_900),
    "swebench_science": (1, 4_740, 3_408),
    "paperbench": (2, 5_004, 1_632),
    "imo_answerbench": (1, 13_128, 13_128),
    "imo_proofbench": (1, 11_329, 11_329),
    "healthbench": (1, 51_056, 51_056),
}
METADATA = ["benchmark", "id", "task_id", "trace_id", "record_type", "n_tokens", "n_train_tokens", "teacher", "harness"]
LOGGER = logging.getLogger(__name__)


def inventory(root: StoragePath, split: str, expected: tuple[int, int, int]) -> dict:
    shards = sorted((root / f"data/{split}/*.parquet").glob(), key=str)
    if len(shards) != expected[0]:
        raise ValueError(f"Unexpected shard count for {split}: {len(shards)}")
    rows: set[str] = set()
    tasks: set[str] = set()
    traces: dict[str, str] = {}
    kinds: Counter[str] = Counter()
    teachers: Counter[str] = Counter()
    harnesses: Counter[str] = Counter()
    tokens = 0
    train_tokens = 0
    for shard in shards:
        with shard.open() as source:
            for batch in pq.ParquetFile(source).iter_batches(columns=METADATA):
                for row in batch.to_pylist():
                    if row["id"] in rows or row["benchmark"] != split:
                        raise ValueError(f"Unexpected split or repeat row in {shard}")
                    if not 0 <= row["n_train_tokens"] <= row["n_tokens"]:
                        raise ValueError(f"Invalid source token count in {shard}")
                    rows.add(row["id"])
                    tasks.add(row["task_id"])
                    if traces.setdefault(row["trace_id"], row["task_id"]) != row["task_id"]:
                        raise ValueError(f"One trace belongs to multiple tasks in {shard}")
                    kinds[row["record_type"]] += 1
                    teachers[row["teacher"]] += 1
                    harnesses[row["harness"]] += 1
                    tokens += row["n_tokens"]
                    train_tokens += row["n_train_tokens"]
    if (len(rows), len(traces)) != expected[1:]:
        raise ValueError(
            f"Source inventory differs from the pinned card for {split}: {len(rows)} rows, {len(traces)} traces"
        )
    return {
        "shards": list(map(str, shards)),
        "rows": len(rows),
        "tasks": len(tasks),
        "traces": len(traces),
        "source_tokens": tokens,
        "source_loss_tokens": train_tokens,
        "record_types": kinds,
        "teachers": teachers,
        "harnesses": harnesses,
    }


def main() -> None:
    configure_coreweave_s3()
    target = StoragePath(ROOT)
    source = target / "source"
    stage(
        DownloadConfig(
            hf_dataset_id=REPO,
            revision=REVISION,
            hf_urls_glob=[f"data/{split}/*.parquet" for split in SPLITS],
            gcs_output_path=str(source),
            read_chunk_size_mib=128,
        )
    )
    splits = {name: inventory(source, name, expected) for name, expected in SPLITS.items()}
    receipt = {"repository": REPO, "revision": REVISION, "license": "cc-by-nc-4.0", "splits": splits}
    (target / "source-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    LOGGER.info(
        "Verified source inventory: %s", {name: (split["rows"], split["traces"]) for name, split in splits.items()}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
