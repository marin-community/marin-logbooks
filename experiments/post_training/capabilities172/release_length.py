# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare length costs starting from the stopping pilot or its longer control."""

from dataclasses import replace
from enum import StrEnum

import click
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactHfModel

from experiments.post_training.capabilities172 import release_budgets, release_dual, release_rl

MATCHED_UPDATES = 16
EARLY_UPDATES = 13
EARLY_SEED = 1721232
PILOT_VERSION = "2026.12.31.2"
CONTROL_VERSION = "2027.01.01.2"
DUAL_VERSION = "2027.01.01.7"


class Arm(StrEnum):
    PILOT = "lengthrl"
    CONTROL = "stop16"
    DUAL = "dual16"
    TREATMENT = "length16"
    SOLVED = "solved16"
    RETAIN = "retain16"
    EARLY = "retain13"
    MEDIAN = "median13"

    @property
    def job_name(self) -> str:
        return f"ih172-release28-{self.value}"


def experiment(version: str, arm: Arm) -> ArtifactStep:
    """Initialize a new optimizer from the selected read-only policy export."""
    if arm == Arm.DUAL:
        parent, revision, step = release_dual.ARM, DUAL_VERSION, release_rl.UPDATES
        source_name = "inputs/ih172-dualstop-exports"
    elif arm in (Arm.RETAIN, Arm.EARLY, Arm.MEDIAN):
        parent, revision, step = Arm.CONTROL.job_name, CONTROL_VERSION, MATCHED_UPDATES
        source_name = "inputs/ih172-stop16-exports"
    else:
        parent, revision, step = release_rl.ARM, PILOT_VERSION, release_rl.UPDATES
        source_name = "inputs/ih172-stoprl-exports"
    exports = ArtifactStep.adopt(source_name, revision, source=f"{parent}/{revision}/exports", read_only=True)
    model = ArtifactHfModel(
        exports, release_rl.TOKENIZER, release_rl.TOKENIZER_REVISION, relative_path=f"global_step_{step}/policy"
    )
    preset = replace(release_rl.stopping_preset(), model=model)
    if arm in (Arm.EARLY, Arm.MEDIAN):
        preset = replace(preset.with_updates(EARLY_UPDATES), checkpoint_every=EARLY_UPDATES, seed=EARLY_SEED)
    elif arm != Arm.PILOT:
        preset = replace(preset.with_updates(MATCHED_UPDATES), checkpoint_every=MATCHED_UPDATES)

    dataset = f"datasets/{arm.job_name}"
    source = release_rl.worked_source()
    if arm == Arm.DUAL:
        data = apply(dataset, release_dual.stage, version=version, source=source, output=OUT)
    elif arm == Arm.CONTROL:
        data = apply(dataset, release_rl.stage, version=version, source=source, output=OUT)
    elif arm in (Arm.SOLVED, Arm.RETAIN, Arm.EARLY, Arm.MEDIAN):
        reference = release_budgets.MEDIAN_LABEL if arm == Arm.MEDIAN else release_budgets.SOLVED_LABEL
        data = apply(
            dataset, release_budgets.stage_solved, version=version, source=source, output=OUT, reference=reference
        )
    else:
        data = apply(dataset, release_budgets.stage, version=version, source=source, exports=exports, output=OUT)
    return release_rl.training_step(arm.job_name, version, preset, data)


@click.command()
@click.option("--arm", type=click.Choice(tuple(arm.value for arm in Arm)), default=Arm.PILOT.value, show_default=True)
@rl_build_options
def main(arm: str) -> ArtifactStep:
    selected = Arm(arm)
    return experiment(resolve_version(selected.job_name, None), selected)


if __name__ == "__main__":
    main()
