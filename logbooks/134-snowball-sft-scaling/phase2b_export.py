# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the October SFT endpoint in Reno with the pinned base generation settings."""

import argparse
import json

import draccus
from phase2_inputs import ROOT as PHASE2_ROOT
from phase2b_prepare import ROOT
from phase2b_train import STEPS, run_name, run_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.ops.export_cpu import CpuExportConfig, export
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

EXPORTER_REVISION = "966b1baaf33c1ecd8c19e0949b9f318162c669d4"
EOS_IDS = [128001, 128009]


def read_json(path: StoragePath) -> dict:
    return json.loads(path.read_text())


def export_arm(seed: int, *, size: int | None = None, steps: int | None = None) -> None:
    run = run_root(seed, size)
    selected = read_json(run / "selected.json")
    target_steps = steps if steps is not None else int(selected.get("planned_updates", STEPS))
    checkpoint = run / "checkpoints" / f"step-{target_steps}"
    metadata = read_json(checkpoint / "metadata.json")
    if selected["checkpoint"] != str(checkpoint) or metadata["step"] != target_steps or metadata["is_temporary"]:
        raise ValueError(f"Phase 2b requires its committed step-{target_steps} checkpoint")
    checksum = digest(metadata)
    base = StoragePath(PHASE2_ROOT) / "base"
    generation = read_json(base / "generation_config.json")
    if generation["eos_token_id"] != EOS_IDS:
        raise ValueError("The September base generation settings changed")
    base_model = read_json(base / "config.json")
    model = read_json(run / "training-config.json")["model"]
    # Training context does not change the native weight shapes or serving position limit.
    model["max_seq_len"] = base_model["max_position_embeddings"]
    root = StoragePath(ROOT) / "exports" / run_name(seed, size)
    destination = root / "hf"
    config = draccus.decode(
        CpuExportConfig,
        {
            "checkpoint": str(checkpoint),
            "metadata_digest": checksum,
            "model": model,
            "destination": str(destination),
            "source_revision": EXPORTER_REVISION,
            "generation_config": generation,
        },
    )
    export(config, accept_completed=True)
    manifest = read_json(destination / "export-manifest.json")
    served = read_json(destination / "config.json")
    if (
        read_json(destination / "generation_config.json") != generation
        or served["max_position_embeddings"] != base_model["max_position_embeddings"]
        or manifest["request"]["config"]["source_revision"] != EXPORTER_REVISION
        or not manifest["shards"]
    ):
        raise ValueError("The export did not preserve the pinned generation settings and exporter identity")
    receipt = {
        "checkpoint": str(checkpoint),
        "checkpoint_metadata_digest": checksum,
        "export": str(destination),
        "export_id": manifest["export_id"],
        "exporter_revision": EXPORTER_REVISION,
        "shards": len(manifest["shards"]),
        "eos_token_id": generation["eos_token_id"],
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    arguments = parser.parse_args()
    configure_coreweave_s3()
    export_arm(arguments.seed, size=arguments.size, steps=arguments.steps)
