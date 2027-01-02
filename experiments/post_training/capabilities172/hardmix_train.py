# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train one matched Hardmix arm from the pinned Snowball release."""

import click
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner

from experiments.post_training.capabilities172 import compact_sft, release_worked
from experiments.sft.launcher import SFTPreset, SFTSpec

VERSION = "2027.01.02.6"
DATA_SHA = {
    "sentence": "99e18e23d7d354cec2c251d53f6e8e5bce5f3698a0529da48499d540c1c12173",
    "literal": "0d8dfcab5d5d4e499e2306e019f8680c96df9b55262430c16bac4268cd71db82",
}
TRAIN_SIZE = 768


def preset(style: str) -> SFTPreset[SFTSpec]:
    """Fit one unpacked pass with a shared schedule and a checked input digest."""
    digest = DATA_SHA[style]
    arm = f"hardmix-{style}"
    name = f"ih172/release28-{arm}/{digest}"
    source = ArtifactStep.adopt(f"inputs/{name}", VERSION, source=f"{arm}/{digest}", read_only=True)
    data = apply(f"documents/{name}", release_worked.stage, version=VERSION, source=source, digest=digest, output=OUT)
    return compact_sft.training_preset(
        arm,
        name,
        data,
        version=VERSION,
        seq_len=release_worked.SEQUENCE_LENGTH,
        updates=TRAIN_SIZE // compact_sft.BATCH,
        learning_rate=1e-6,
    )


@click.command()
@click.argument("style", type=click.Choice(tuple(DATA_SHA)))
@click.option("--run", is_flag=True)
def train(style: str, run: bool):
    StepRunner().run([preset(style).model().step.lower()], dry_run=not run)


if __name__ == "__main__":
    train()
