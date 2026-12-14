# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the three completed Phase 2 and 3 checkpoints without loading weights."""

import json

from levanter.checkpoint_manifest import read_manifest
from phase2_inputs import ROOT as PHASE2
from phase2_train import RUN_ID
from phase3_inputs import ROOT as PHASE3
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest


def checkpoint_receipt(run: StoragePath, step: int, source: str, *, phase2: bool) -> dict:
    selected = json.loads((run / "selected.json").read_text())
    checkpoint = run / f"checkpoints/step-{step}"
    if selected["checkpoint"] != str(checkpoint):
        raise ValueError(f"Unexpected selected endpoint in {run}")
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    if metadata["step"] != step or metadata.get("is_temporary") is not False:
        raise ValueError(f"Expected permanent step {step} at {checkpoint}")
    metadata_digest = digest(metadata)
    provenance = selected if phase2 else json.loads((run / "training-source.json").read_text())
    if provenance["source_revision"] != source or (not phase2 and selected["digest"] != metadata_digest):
        raise ValueError(f"Checkpoint provenance disagrees with the recorded submission: {checkpoint}")
    manifest = read_manifest(str(checkpoint))
    if manifest is None or not any(name.startswith(("params/", "state/params/")) for name in manifest.array_paths):
        raise ValueError(f"Native checkpoint manifest lacks parameter arrays: {checkpoint}")
    return {
        "checkpoint": str(checkpoint),
        "metadata": metadata,
        "metadata_digest": metadata_digest,
        "array_count": len(manifest.array_paths),
        "source_revision": source,
    }


def main() -> None:
    configure_coreweave_s3()
    endpoints = {
        "phase2": checkpoint_receipt(
            StoragePath(PHASE2) / f"runs/{RUN_ID}", 292, "dd06240981beec71267576907634b167cbdccaf6", phase2=True
        ),
        **{
            arm: checkpoint_receipt(
                StoragePath(PHASE3) / f"runs/{arm}/n1000", 5, "88a0eedce136e15b6a6eaa2328a531ba2dbfb750", phase2=False
            )
            for arm in ("pooled", "deepswe")
        },
    }
    payload = json.dumps(endpoints, sort_keys=True, indent=2) + "\n"
    (StoragePath(PHASE3) / "completed-endpoints-v1.json").write_text(payload)
    print(payload, flush=True)


if __name__ == "__main__":
    main()
