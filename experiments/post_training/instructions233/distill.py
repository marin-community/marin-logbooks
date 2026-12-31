# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the learning-rate effect on the same verified, balanced training conversations."""

import hashlib
import os
from dataclasses import dataclass, replace

from marin.execution.lazy import OUT, apply
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.instructions233 import interleave, train, verify_training
from experiments.sft.launcher import ArtifactDatasetSpec, SFTPreset, SFTSpec, main

DIGEST = "9e03b1284fdf93b778d0b9b85feb47a6f77e040d407b64c363d2a6872d15fec8"
MIXED_DIGEST = "fd12d3b5cf7f916b3909d87f8e4deed3c22ae7ac9e29e50c4e5deb7c19146349"
STEPS = 24


@dataclass(frozen=True)
class Treatment:
    rate: float
    digest: str
    batch: int
    template: str


TREATMENTS = {
    "gentle": Treatment(3e-7, DIGEST, 16, verify_training.TEMPLATE),
    "standard": Treatment(1e-6, DIGEST, 16, verify_training.TEMPLATE),
    "mixed": Treatment(3e-7, MIXED_DIGEST, 32, interleave.TEMPLATE),
}


def stage(*, source: str, digest: str, rows: int, output: str) -> None:
    """Verify the immutable training input before constructing a Levanter cache."""
    data = StoragePath(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest or len(data.splitlines()) != rows:
        raise ValueError("Unexpected training rows")
    directory = StoragePath(output)
    directory.mkdirs()
    (directory / "workshop.jsonl").write_bytes(data)


def preset(label: str, prefix: str) -> SFTPreset[SFTSpec]:
    arm = TREATMENTS[label]
    data = apply(
        f"documents/ih233/workshop-{label}",
        stage,
        version=train.VERSION,
        source=f"{prefix}/training/{arm.digest}.jsonl",
        digest=arm.digest,
        rows=arm.batch * STEPS,
        output=OUT,
    )
    dataset = ArtifactDatasetSpec("workshop", data, "workshop.jsonl", 1.0)
    result = train.snowball(
        label,
        f"workshop-{label}",
        dataset,
        arm.template,
        verify_training.CONTEXT,
        arm.batch,
        STEPS,
        arm.rate,
    )
    recipe = replace(
        result.recipe,
        per_device_parallelism=1,
        token_weighted_accumulation=True,
        hf_save_dtype="bfloat16",
    )
    return replace(result, recipe=recipe)


if __name__ == "__main__":
    storage = os.environ["MARIN_PREFIX"].rstrip("/")
    main([preset(label, storage) for label in TREATMENTS])
