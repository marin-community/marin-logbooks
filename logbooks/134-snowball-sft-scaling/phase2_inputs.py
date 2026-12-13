# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the pinned September Snowball base directly into the Reno bucket."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from marin.datakit.download.huggingface import DownloadConfig, plan_download, stream_file_to_fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
BASE_REVISION = "fe666478454e79fe6027a0bab0388d9abd68f51a"
ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1"


def stage_base() -> None:
    configure_coreweave_s3()
    prefix = f"{ROOT}/base"
    plan = plan_download(
        DownloadConfig(
            hf_dataset_id=BASE,
            revision=BASE_REVISION,
            hf_repo_type_prefix="",
            gcs_output_path=prefix,
            read_chunk_size_mib=128,
        )
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(stream_file_to_fsspec, plan.tasks):
            logging.info("Staged file: %s", result)
    root = StoragePath(prefix)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if len(shards) != 39 or not all((root / name).exists() for name in shards):
        raise ValueError("Incomplete September base weight upload")
    (StoragePath(ROOT) / "base-receipt.json").write_text(
        json.dumps({"repo": BASE, "revision": BASE_REVISION, "base": prefix, "shards": shards}, indent=2)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    stage_base()
