# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Repair EOS metadata in completed regional Snowball exports."""

import hashlib
import json
from pathlib import Path

from levanter.compat.hf_generation_config import GENERATION_CONFIG_FILENAME
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.long_loop.sft_runtime.export_writer import MANIFEST_FILENAME, read_base_eos_ids

ROOT = StoragePath("s3://marin-rno2a/marin/experiments/sftscale134")
LANE = Path(__file__).parent
RECEIPT = ROOT / "eos-repair-v1/metadata.json"


def repair(path: StoragePath, base: StoragePath) -> dict:
    manifest = path / MANIFEST_FILENAME
    before_manifest = manifest.read_bytes()
    ids = list(read_base_eos_ids(base))
    target = conditional_object(str(path / GENERATION_CONFIG_FILENAME))
    before = target.read()
    settings = json.loads(before.data) if before else {}
    previous = settings.get("eos_token_id")
    if previous != ids:
        settings["eos_token_id"] = ids
        target.write(
            (json.dumps(settings, indent=2, sort_keys=True) + "\n").encode(),
            expected_version=before.version if before else None,
        )
    after = target.read()
    assert after is not None and json.loads(after.data)["eos_token_id"] == ids
    if manifest.read_bytes() != before_manifest:
        raise ValueError(f"Export changed during metadata repair: {path}")
    return {
        "model": str(path),
        "base": str(base),
        "export_id": json.loads(before_manifest)["export_id"],
        "weights_manifest_sha256": hashlib.sha256(before_manifest).hexdigest(),
        "prior_eos": previous,
        "eos": ids,
        "generation_config_sha256": hashlib.sha256(after.data).hexdigest(),
    }


def main() -> None:
    configure_coreweave_s3()
    october = ROOT / "inputs-v1/base"
    september = ROOT / "phase2-v1/base"
    paths = {
        config.stem.removeprefix("model-"): (ROOT / f"exports/{config.stem.removeprefix('model-')}-v1/hf", october)
        for config in sorted(LANE.glob("model-n*.yaml"))
        if config.stem != "model-n0"
    }
    paths["phase2-sft"] = (ROOT / "phase2-v1/exports/snowball-0921-sft-v1/hf", september)
    for manifest in (ROOT / f"phase3-v1/exports/*/*/hf/{MANIFEST_FILENAME}").glob():
        export = manifest.parent
        paths[f"phase3-{export.parent.parent.name}-{export.parent.name}"] = (export, october)
    results = {}
    for name, (path, base) in sorted(paths.items()):
        results[name] = repair(path, base)
        print(json.dumps({"name": name, **results[name]}), flush=True)
    RECEIPT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
