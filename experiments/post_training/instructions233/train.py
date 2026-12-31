# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare direct and contrastive event updates from the same v0.25 release."""

import json
from dataclasses import dataclass, replace

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.instructions233 import collect, practice
from experiments.post_training.snowball_sft import OPENTHOUGHTS_SPEC, snowball_resources
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTPreset, main

VERSION = "2026.12.31.1"
SEED = 23330
BATCH = 64
STEPS = 24
LENGTH = 512
TEMPLATE = "{%- set enable_thinking = true -%}" + MARIN_CHAT_TEMPLATE


@dataclass(frozen=True)
class Source:
    output_path: str
    arm: practice.Arm
    pairs: int
    seed: int


def write_examples(config: Source) -> Artifact:
    """Generate paired practice in the same storage region as training."""
    rows = practice.examples(config.seed, config.pairs, config.arm)
    directory = StoragePath(config.output_path)
    directory.mkdirs()
    (directory / "events.jsonl").write_text(
        "".join(json.dumps({"messages": row}, ensure_ascii=False) + "\n" for row in rows)
    )
    return Artifact(path=config.output_path)


def preset(arm: practice.Arm) -> SFTPreset:
    """Hold targets, optimizer, token budget and ordering fixed across input treatments."""

    def source(ctx: StepContext) -> Source:
        return Source(ctx.output_path, arm, STEPS * BATCH // 2, SEED)

    data = ArtifactStep(
        name=f"documents/ih233/events-{arm}",
        version=VERSION,
        artifact_type=Artifact,
        run=write_examples,
        build_config=source,
    )
    base = OPENTHOUGHTS_SPEC
    if not isinstance(base.model, HFModel):
        raise TypeError("Expected a hub initializer")
    spec = replace(
        base,
        name=f"checkpoints/ih233/events-{arm}",
        version=VERSION,
        model=replace(base.model, model_ref=collect.MODELS["snowball"]),
        datasets=[ArtifactDatasetSpec("events", data, "events.jsonl", 1.0)],
        chat_template=TEMPLATE,
        seq_len=LENGTH,
        pack=False,
        batch_size=BATCH,
        num_train_steps=STEPS,
        checkpointer=replace(base.checkpointer, save_interval=None),
        optimizer=replace(base.optimizer, learning_rate=1e-6),
        env_vars=(("WANDB_MODE", "offline"),),
    )
    return SFTPreset(arm.value, spec, replace(snowball_resources(4), preemptible=True))


if __name__ == "__main__":
    main([preset(arm) for arm in practice.Arm])
