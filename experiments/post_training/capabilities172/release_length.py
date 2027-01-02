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
from marin.training.training import LevanterCheckpoint
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

from experiments.post_training.capabilities172 import (
    compact_sft,
    materialize,
    preference_pairs,
    release_budgets,
    release_dual,
    release_rl,
)

BOTH_SHORTEST = "both_shortest"
MATCHED_UPDATES = 16
PREF_BUDGET_TOKENS = 2048
EARLY_UPDATES = 13
EARLY_SEED = 1721232
PILOT_VERSION = "2026.12.31.2"
CONTROL_VERSION = "2027.01.01.2"
DUAL_VERSION = "2027.01.01.7"
DUAL16_VERSION = "2027.01.01.8"
DUAL_SHORT_VERSION = "2027.01.01.9"
PREFMEM_VERSION = "2027.01.02.2"


class Arm(StrEnum):
    PILOT = "lengthrl"
    CONTROL = "stop16"
    DUAL = "dual16"
    DUAL_SHORT = "dualshort"
    DUAL_MORE = "dualmore"
    DUAL_MEDIAN = "dualmedian"
    DUAL_TAIL = "dualtail"
    DUAL_BOTH = "dualboth"
    BOTH_13 = "both13"
    PREF_SOLVE = "prefsolve"
    PREF_BUDGET = "prefbudget"
    TREATMENT = "length16"
    SOLVED = "solved16"
    RETAIN = "retain16"
    EARLY = "retain13"
    MEDIAN = "median13"

    @property
    def job_name(self) -> str:
        return f"ih172-release28-{self.value}"


def label_dual_training(task: TaskSpec, reference: str) -> TaskSpec:
    """Apply the selected length rule to the requested training modes."""
    mode = task.labels[release_dual.MODE]
    if reference == BOTH_SHORTEST and mode in ("algebra", "gsm"):
        return release_budgets.label_solved(task, release_budgets.SOLVED_LABEL)
    if mode == "gsm":
        return task
    if mode != "algebra":
        raise ValueError("Unknown stopping mode")
    return release_budgets.label_solved(task, reference)


def stage_dual_length(*, source: str, output: str, reference: str) -> None:
    train, monitor = release_dual.panels((StoragePath(source) / compact_sft.TRAIN_FILE).read_bytes())
    materialize.write_panel(output, "train.parquet", [label_dual_training(task, reference) for task in train])
    materialize.write_panel(output, "validation.parquet", monitor)


def initial_model(arm: Arm) -> ArtifactHfModel:
    """Resolve a Levanter step directory or a SkyRL policy export."""
    if arm in (Arm.PREF_SOLVE, Arm.PREF_BUDGET):
        policy = ArtifactStep.adopt(
            "models/ih172-prefmem-step11",
            PREFMEM_VERSION,
            source=f"checkpoints/ih172/release28-prefmem/{preference_pairs.DATA_SHA}/{PREFMEM_VERSION}/hf/step-11",
            kind=LevanterCheckpoint,
            read_only=True,
        )
        return ArtifactHfModel(policy, release_rl.TOKENIZER, release_rl.TOKENIZER_REVISION, relative_path="")

    if arm in (Arm.DUAL_MORE, Arm.DUAL_MEDIAN, Arm.DUAL_TAIL, Arm.DUAL_BOTH, Arm.BOTH_13):
        parent, revision, step = Arm.DUAL_SHORT.job_name, DUAL_SHORT_VERSION, MATCHED_UPDATES
        source_name = "inputs/ih172-dualshort-exports"
    elif arm == Arm.DUAL_SHORT:
        parent, revision, step = Arm.DUAL.job_name, DUAL16_VERSION, MATCHED_UPDATES
        source_name = "inputs/ih172-dual16-exports"
    elif arm == Arm.DUAL:
        parent, revision, step = release_dual.ARM, DUAL_VERSION, release_rl.UPDATES
        source_name = "inputs/ih172-dualstop-exports"
    elif arm in (Arm.RETAIN, Arm.EARLY, Arm.MEDIAN):
        parent, revision, step = Arm.CONTROL.job_name, CONTROL_VERSION, MATCHED_UPDATES
        source_name = "inputs/ih172-stop16-exports"
    else:
        parent, revision, step = release_rl.ARM, PILOT_VERSION, release_rl.UPDATES
        source_name = "inputs/ih172-stoprl-exports"
    exports = ArtifactStep.adopt(source_name, revision, source=f"{parent}/{revision}/exports", read_only=True)
    return ArtifactHfModel(
        exports, release_rl.TOKENIZER, release_rl.TOKENIZER_REVISION, relative_path=f"global_step_{step}/policy"
    )


def experiment(version: str, arm: Arm) -> ArtifactStep:
    """Initialize a new optimizer from the selected read-only policy export."""
    model = initial_model(arm)
    preset = replace(release_rl.stopping_preset(), model=model)
    if arm in (Arm.EARLY, Arm.MEDIAN, Arm.BOTH_13):
        preset = replace(preset.with_updates(EARLY_UPDATES), checkpoint_every=EARLY_UPDATES, seed=EARLY_SEED)
    elif arm != Arm.PILOT:
        preset = replace(preset.with_updates(MATCHED_UPDATES), checkpoint_every=MATCHED_UPDATES)

    dataset = f"datasets/{arm.job_name}"
    source = release_rl.worked_source()
    if arm in (
        Arm.DUAL_SHORT,
        Arm.DUAL_MORE,
        Arm.DUAL_MEDIAN,
        Arm.DUAL_TAIL,
        Arm.DUAL_BOTH,
        Arm.BOTH_13,
        Arm.PREF_SOLVE,
        Arm.PREF_BUDGET,
    ):
        reference = {
            Arm.DUAL_SHORT: release_budgets.SOLVED_LABEL,
            Arm.DUAL_MORE: release_budgets.SOLVED_LABEL,
            Arm.DUAL_MEDIAN: release_budgets.MEDIAN_LABEL,
            Arm.DUAL_TAIL: release_budgets.TAIL_LABEL,
            Arm.DUAL_BOTH: BOTH_SHORTEST,
            Arm.BOTH_13: BOTH_SHORTEST,
            Arm.PREF_SOLVE: BOTH_SHORTEST,
            Arm.PREF_BUDGET: BOTH_SHORTEST,
        }[arm]
        data = apply(dataset, stage_dual_length, version=version, source=source, output=OUT, reference=reference)
    elif arm == Arm.DUAL:
        data = apply(dataset, release_dual.stage, version=version, source=source, output=OUT)
    elif arm == Arm.CONTROL:
        data = apply(dataset, release_rl.stage, version=version, source=source, output=OUT)
    elif arm in (Arm.SOLVED, Arm.RETAIN, Arm.EARLY, Arm.MEDIAN):
        reference = release_budgets.MEDIAN_LABEL if arm == Arm.MEDIAN else release_budgets.SOLVED_LABEL
        data = apply(
            dataset, release_budgets.stage_solved, version=version, source=source, output=OUT, reference=reference
        )
    else:
        data = apply(dataset, release_budgets.stage, version=version, source=source, exports=model.step, output=OUT)
    rollout_tokens = PREF_BUDGET_TOKENS if arm == Arm.PREF_BUDGET else release_rl.REPLY_LIMIT
    return release_rl.training_step(arm.job_name, version, preset, data, rollout_tokens=rollout_tokens)


@click.command()
@click.option("--arm", type=click.Choice(tuple(arm.value for arm in Arm)), default=Arm.PILOT.value, show_default=True)
@rl_build_options
def main(arm: str) -> ArtifactStep:
    selected = Arm(arm)
    return experiment(resolve_version(selected.job_name, None), selected)


if __name__ == "__main__":
    main()
