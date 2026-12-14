# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the verified permanent endpoint of one Phase 3 model."""

import argparse
import json
import math

from phase3_inputs import ROOT
from phase3_train import DOSES
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.sft_scaling import export_model


def export(arm: str, size: str) -> None:
    root = StoragePath(ROOT)
    run = root / f"runs/{arm}/n{size}"
    step = math.ceil(DOSES[arm][size] / 200)
    checkpoint = run / f"checkpoints/step-{step}"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    selected = json.loads((run / "selected.json").read_text())
    source = json.loads((run / "training-source.json").read_text())
    if (
        selected["checkpoint"] != str(checkpoint)
        or selected["digest"] != digest(metadata)
        or metadata["step"] != step
        or metadata.get("is_temporary") is not False
    ):
        raise ValueError(f"Expected verified permanent Phase 3 step {step}: {checkpoint}")
    export_model(str(checkpoint), source["source_revision"], str(root / f"exports/{arm}/n{size}/hf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=DOSES)
    parser.add_argument("size")
    args = parser.parse_args()
    if args.size not in DOSES[args.arm]:
        parser.error(f"Unknown dose: {args.arm}/{args.size}")
    configure_coreweave_s3()
    export(args.arm, args.size)
