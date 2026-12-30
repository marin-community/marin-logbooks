# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Materialize a teacher or direct RL checkpoint for inference on a temporary local disk."""

import sys
from pathlib import Path

import fsspec
from cloud.iris.hf_model_cache import stage_artifact_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from safetensors.torch import load_file

from experiments.post_training.pedagogical_rl.policy import load_policy
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION
from experiments.post_training.pedagogical_rl.student import export_student


def restore(checkpoint: str, directory: Path, rank: int) -> None:
    configure_coreweave_s3()
    base = directory / "model"
    stage_artifact_model(MODEL, MODEL_REVISION, str(base))
    fs, source = fsspec.core.url_to_fs(checkpoint)
    local = directory / "adapters.safetensors"
    fs.get_file(f"{source}/adapters.safetensors", str(local))
    adapters = load_file(str(local))
    model = load_policy(base, list(range(8)), rank)
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(adapters) != expected:
        raise ValueError("Unexpected checkpoint projection set")
    model.load_state_dict(adapters, strict=False)
    export_student(model, base, directory / "merged")


if __name__ == "__main__":
    restore(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
