# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from marinskyrl.model_manifest import ModelManifestFile, build_model_manifest, sha256_file
from rigging.filesystem.storage_path import StoragePath
from stage_snowball import stage_snapshot


def test_staged_shard_must_match_pinned_manifest(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    entries = []
    for name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
        file = source / name
        file.write_bytes(b"original")
        entries.append(ModelManifestFile(path=name, size=file.stat().st_size, sha256=sha256_file(file)))
    manifest = build_model_manifest(tuple(entries), None, None, tokenizer_mode="policy")
    (source / MODEL_MANIFEST_FILENAME).write_text(manifest.model_dump_json())
    uri = StoragePath(str(source))
    stage_snapshot(uri, tmp_path / "verified", manifest.identity)
    assert (tmp_path / "verified/model.safetensors").read_bytes() == b"original"
    (source / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="model.safetensors"):
        stage_snapshot(uri, tmp_path / "rejected", manifest.identity)
