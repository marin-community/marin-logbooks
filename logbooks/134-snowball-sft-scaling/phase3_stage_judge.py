# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the upstream pinned FP8 judge weights directly into Reno S3."""

import json
import logging

from marin.datakit.download.huggingface import DownloadConfig
from phase2_inputs import stage
from phase3_inputs import ROOT
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

JUDGE_REPO = "Qwen/Qwen3.8-27B-FP8"
JUDGE_REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
JUDGE_ROOT = f"{ROOT}/evaluation-inputs/qwen38-27b-fp8"


def main() -> None:
    configure_coreweave_s3()
    stage(
        DownloadConfig(
            JUDGE_REPO, JUDGE_REVISION, hf_repo_type_prefix="", gcs_output_path=JUDGE_ROOT, read_chunk_size_mib=128
        )
    )
    root = StoragePath(JUDGE_ROOT)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if not shards or not all((root / name).exists() for name in shards):
        raise ValueError(f"Incomplete FP8 judge export at {root}")
    receipt = {"repository": JUDGE_REPO, "revision": JUDGE_REVISION, "model": JUDGE_ROOT, "shards": shards}
    (root / "staging-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
