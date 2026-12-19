# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage and check the regional Snowball v0.1 snapshot on one GB200 tray."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from marinskyrl.model_manifest import ModelManifest, ModelManifestFile, sha256_file
from rigging.filesystem.storage_path import StoragePath

# All 39 shard digests and sizes match the pinned adc0078a Hugging Face revision.
SNOWBALL_MANIFEST = "sha256:0df959ace8e8ed556302a8a1e4f212f7d49fe39765a9b1834a7873cf09754003"


def stage_snapshot(source: StoragePath, destination: Path, expected_identity: str) -> None:
    """Download only manifest files and verify their contents before starting either engine."""
    manifest = ModelManifest.model_validate_json((source / MODEL_MANIFEST_FILENAME).read_bytes())
    if manifest.identity != expected_identity:
        raise ValueError(f"Unexpected regional model manifest at {source}")
    destination.mkdir()

    def download(entry: ModelManifestFile) -> None:
        target = destination / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        (source / entry.path).download_to(str(target))
        if target.stat().st_size != entry.size or sha256_file(target) != entry.sha256:
            raise ValueError(f"File differs from pinned snapshot: {entry.path}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(download, manifest.files):
            pass


if __name__ == "__main__":
    stage_snapshot(StoragePath(sys.argv[1]), Path(sys.argv[2]), SNOWBALL_MANIFEST)
    print(f"AGENTX_CHECKPOINT_VERIFIED {SNOWBALL_MANIFEST}", flush=True)
