# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train on verified conversations and continue Guided on shell demonstrations."""

import hashlib
import os
from dataclasses import dataclass, replace

from marin.execution.lazy import OUT, apply
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.instructions233 import collect, interleave, train, verify_training
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTPreset, SFTSpec, main

DIGEST = "9e03b1284fdf93b778d0b9b85feb47a6f77e040d407b64c363d2a6872d15fec8"
MIXED_DIGEST = "fd12d3b5cf7f916b3909d87f8e4deed3c22ae7ac9e29e50c4e5deb7c19146349"
ACTION_DIGEST = "9d9a7905aca7b44cd34e1ee199efed08d90659dda10fa07410c937ceed00ec79"


@dataclass(frozen=True)
class Treatment:
    rate: float
    digest: str
    batch: int
    template: str
    steps: int = 24
    length: int = verify_training.CONTEXT


TREATMENTS = {
    "gentle": Treatment(3e-7, DIGEST, 16, verify_training.TEMPLATE),
    "standard": Treatment(1e-6, DIGEST, 16, verify_training.TEMPLATE),
    "mixed": Treatment(3e-7, MIXED_DIGEST, 32, interleave.TEMPLATE),
    "actions": Treatment(5e-7, ACTION_DIGEST, 32, interleave.TEMPLATE, steps=64, length=1024),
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
        rows=arm.batch * arm.steps,
        output=OUT,
    )
    dataset = ArtifactDatasetSpec("workshop", data, "workshop.jsonl", 1.0)
    result = train.snowball(
        label,
        f"workshop-{label}",
        dataset,
        arm.template,
        arm.length,
        arm.batch,
        arm.steps,
        arm.rate,
    )
    recipe = replace(
        result.recipe,
        per_device_parallelism=1,
        token_weighted_accumulation=True,
        hf_save_dtype="bfloat16",
    )
    if label == "actions":
        if not isinstance(recipe.model, HFModel):
            raise TypeError("Expected a Hugging Face initializer")
        guided = f"{prefix}/checkpoints/ih233/guided/2026.12.31.30/exports/global_step_75/policy"
        model = replace(recipe.model, model_ref=guided, tokenizer_path=collect.MODELS["snowball"])
        recipe = replace(recipe, model=model)
    return replace(result, recipe=recipe)


if __name__ == "__main__":
    storage = os.environ["MARIN_PREFIX"].rstrip("/")
    main([preset(label, storage) for label in TREATMENTS])
