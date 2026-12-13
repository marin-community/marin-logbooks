# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage pinned Phase 2 inputs directly into the Reno bucket."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from marin.datakit.download.huggingface import DownloadConfig, plan_download, stream_file_to_fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BASE = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
BASE_REVISION = "fe666478454e79fe6027a0bab0388d9abd68f51a"
DATA = "nvidia/Open-SWE-Traces"
DATA_REVISION = "e192b26a43b8d09f156eeee781aef8e6bd5108ba"
DATA_FILES = "data/minisweagent/qwen38_27b/*/*.parquet"
ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1"


def stage(config: DownloadConfig) -> None:
    plan = plan_download(config)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(stream_file_to_fsspec, plan.tasks):
            logging.info("Staged file: %s", result)


def stage_base() -> None:
    root = StoragePath(ROOT) / "base"
    stage(
        DownloadConfig(BASE, BASE_REVISION, hf_repo_type_prefix="", gcs_output_path=str(root), read_chunk_size_mib=128)
    )
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if len(shards) != 39 or not all((root / name).exists() for name in shards):
        raise ValueError("Incomplete September base weight upload")
    (StoragePath(ROOT) / "base-receipt.json").write_text(
        json.dumps({"repo": BASE, "revision": BASE_REVISION, "base": str(root), "shards": shards}, indent=2)
    )


def stage_data() -> None:
    root = StoragePath(ROOT) / "source-v12"
    stage(DownloadConfig(DATA, DATA_REVISION, [DATA_FILES], str(root), read_chunk_size_mib=128))
    shards = sorted(map(str, (root / DATA_FILES).glob()))
    if len(shards) != 44:
        raise ValueError(f"Expected 44 pinned Qwen3.8-27B mini-swe-agent shards, found {len(shards)}")
    (StoragePath(ROOT) / "data-receipt.json").write_text(
        json.dumps({"repo": DATA, "revision": DATA_REVISION, "license": "cc-by-4.0", "shards": shards}, indent=2)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("base", "data"), nargs="?", default="base")
    configure_coreweave_s3()
    {"base": stage_base, "data": stage_data}[parser.parse_args().stage]()
