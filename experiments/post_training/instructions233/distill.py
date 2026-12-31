# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the learning-rate effect on the same verified, balanced training conversations."""

import hashlib
from dataclasses import replace

from marin.execution.lazy import OUT, apply
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.instructions233 import train, verify_training
from experiments.sft.launcher import ArtifactDatasetSpec, SFTPreset, SFTSpec, main

DIGEST = "9e03b1284fdf93b778d0b9b85feb47a6f77e040d407b64c363d2a6872d15fec8"
BATCH = 16
STEPS = 24
RATES = {"gentle": 3e-7, "standard": 1e-6}


def stage(*, source: str, digest: str, output: str) -> None:
    """Verify the immutable training input before constructing a Levanter cache."""
    data = StoragePath(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest or len(data.splitlines()) != BATCH * STEPS:
        raise ValueError("Unexpected training rows")
    directory = StoragePath(output)
    directory.mkdirs()
    (directory / "workshop.jsonl").write_bytes(data)


def preset(label: str) -> SFTPreset[SFTSpec]:
    data = apply(
        f"documents/ih233/workshop-{label}",
        stage,
        version=train.VERSION,
        source=f"s3://marin-us-east-02a/tmp/ttl=7d/ih233/training/{DIGEST}.jsonl",
        digest=DIGEST,
        output=OUT,
    )
    dataset = ArtifactDatasetSpec("workshop", data, "workshop.jsonl", 1.0)
    result = train.snowball(
        label,
        f"workshop-{label}",
        dataset,
        verify_training.TEMPLATE,
        verify_training.CONTEXT,
        BATCH,
        STEPS,
        RATES[label],
    )
    recipe = replace(
        result.recipe,
        per_device_parallelism=1,
        token_weighted_accumulation=True,
        hf_save_dtype="bfloat16",
    )
    return replace(result, recipe=recipe)


if __name__ == "__main__":
    main([preset(label) for label in RATES])
