# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""On-policy stopping trials on disjoint Snowball algebra training questions."""

import json
import random
from dataclasses import replace

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactDataSource, ArtifactHfModel, SkyRLSpec, SkyRLTopology
from marin.training.training import LevanterCheckpoint
from rigging.filesystem.storage_path import StoragePath
from skyrlrecipe import RecipePatch, SkyRLRecipe, sections
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)

from experiments.post_training.capabilities172 import (
    compact_sft,
    launch,
    materialize,
    release_direct,
    release_distill,
    release_practice,
    release_worked,
)
from experiments.post_training.rl_compose import run_step
from experiments.post_training.rl_presets import Preset, Training
from experiments.post_training.snowball_rl import SNOWBALL

ARM = "ih172-release28-stoprl"
SEED = 1721231
UPDATES = 2
REPLY_LIMIT = 4096
TOKENIZER = "open-athena/Snowball-Smartie-RL-2026.10.15.32-step14"
TOKENIZER_REVISION = "6783e9743478bd25a9ce03ab3460e84d6a9814b0"


def algebra_task(index: int, question: str, target: str) -> TaskSpec:
    """Keep the release prompt and anchored math grader, with no grading text in context."""
    options = release_practice.request_options({"family": "algebra", "question": question}, index)
    return TaskSpec(
        id=f"{ARM}-{index}-algebra",
        source=Source(
            dataset="ih172-worked/algebra",
            revision=release_practice.TRAIN_SHA,
            row=str(index),
            importer_revision="172.1",
        ),
        context=ConversationInput(events=tuple(TextMessage(**message) for message in options["messages"])),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=VerifyitGrader(mode="math", parameters={"expected": target}),
    )


def panels(raw: bytes) -> tuple[list[TaskSpec], list[TaskSpec]]:
    """Partition the pinned training source. The monitor is internal to this training trial."""
    questions = release_practice.training_questions(raw)
    references = {
        row["messages"][0]["content"]: row["messages"][-1]["content"] for row in map(json.loads, raw.splitlines())
    }
    tasks = [
        algebra_task(i, item["question"], release_direct.target_for("algebra", references[item["question"]]))
        for i, item in enumerate(questions)
        if item["family"] == "algebra"
    ]
    if len(tasks) != release_practice.TRAIN_COUNTS["algebra"] or len(
        {t.context.events[0].content for t in tasks}
    ) != len(tasks):
        raise ValueError("Expected distinct algebra training questions")
    random.Random(SEED).shuffle(tasks)
    return tasks[materialize.SMOKE_ROWS :], tasks[: materialize.SMOKE_ROWS]


def stage(*, source: str, output: str) -> None:
    train, monitor = panels((StoragePath(source) / compact_sft.TRAIN_FILE).read_bytes())
    materialize.write_panel(output, "train.parquet", train)
    materialize.write_panel(output, "validation.parquet", monitor)


def stopping_preset() -> Preset:
    """Use one Reno Snowball policy, one rollout engine and no draft model."""
    base = SNOWBALL.by_name["data-medium"].with_updates(UPDATES)
    layout = replace(
        base.recipe.layout, priority="interactive", cluster=launch.RENO_CLUSTER, job_timeout_seconds=2 * 3600
    )
    source = (
        f"checkpoints/ih172/release28-boxperiod/{release_distill.BOX_PERIOD_SHA}/{release_distill.VERSION}/hf/step-16"
    )
    model = ArtifactStep.adopt(
        "models/ih172-boxperiod-step16",
        release_distill.VERSION,
        source=source,
        kind=LevanterCheckpoint,
        read_only=True,
    )
    return replace(
        base,
        seed=SEED,
        recipe=replace(base.recipe, layout=layout),
        model=ArtifactHfModel(model, TOKENIZER, TOKENIZER_REVISION, relative_path=""),
        default_draft=None,
        checkpoints="latest",
        checkpoint_every=UPDATES,
        export="latest",
        retention=replace(base.retention, checkpoints_in_run_output=True),
    )


def stopping_recipe(preset: Preset, *, rollout_tokens: int = REPLY_LIMIT) -> SkyRLRecipe:
    """Reward verified answers and clean termination without charging for successful length."""
    arm = materialize.PracticeArm("direct", SEED, SEED, rollout_tokens=rollout_tokens, learning_rate=5e-7)
    base = launch.recipe(preset, True, arm)
    shaping = sections.TrajectoryRewardShaping(
        enabled=True,
        reasoning_span=sections.ReasoningSpan(penalty=0.25, target="rollout"),
        loop=sections.Loop(penalty=0.25),
        non_termination=sections.NonTermination(penalty=0.25),
        overlong=sections.Overlong(penalty_scale=0.0),
        successful_length=sections.SuccessfulLength(penalty_per_token=0.0),
    )
    return base.merge(
        RecipePatch(
            data=sections.Data(shuffle=preset.updates > UPDATES),
            trainer=sections.Trainer(rollout_buffer=sections.RolloutBuffer(max_staleness_steps=0)),
            generator=sections.Generator(trajectory_reward_shaping=shaping),
        )
    )


def check_prompt_pool(batch_size: int, buffer: sections.RolloutBuffer, available: int) -> None:
    """Cover the first two updates without reuse and keep one spare prompt beyond open batches."""
    window = buffer.dispatch_batches or buffer.max_staleness_steps + 1
    required = max(UPDATES * batch_size, window * batch_size + 1)
    if available < required:
        raise ValueError(f"Stopping trial needs {required} distinct training prompts, found {available}")


def worked_source() -> ArtifactStep:
    return ArtifactStep.adopt(
        "inputs/ih172-rl-worked", release_worked.VERSION, source=f"worked/{release_practice.TRAIN_SHA}", read_only=True
    )


def experiment(version: str) -> ArtifactStep:
    """Train a two-update stopping pilot and export the terminal checkpoint."""
    data = apply(f"datasets/{ARM}", stage, version=version, source=worked_source(), output=OUT)
    return training_step(ARM, version, stopping_preset(), data)


def training_step(
    name: str, version: str, preset: Preset, data: ArtifactStep, *, rollout_tokens: int = REPLY_LIMIT
) -> ArtifactStep:
    """Use the same synchronous training and evaluation settings for both stages."""
    layout = preset.recipe.layout
    workload = layout.workload
    if not isinstance(workload, Training) or layout.priority != "interactive":
        raise ValueError("Requires interactive training")
    plan = workload.plan
    recipe = stopping_recipe(preset, rollout_tokens=rollout_tokens)
    check_prompt_pool(
        plan.train_batch_size,
        recipe.trainer.rollout_buffer,
        release_practice.TRAIN_COUNTS["algebra"] - materialize.SMOKE_ROWS,
    )
    spec = SkyRLSpec(
        name=name,
        version=version,
        model=preset.model,
        config_yaml=yaml.safe_dump(recipe.to_skyrl(), sort_keys=False),
        train_data=workload.training_data(data),
        validation_data=(ArtifactDataSource(data, relative_path="validation.parquet"),),
        evaluation_data=(),
        topology=SkyRLTopology(
            num_nodes=plan.num_nodes, gpus_per_node=plan.gpus_per_node, gpu_variant=layout.gpu_variant, role_plan=plan
        ),
        retention=preset.retention,
        seed=preset.seed,
    )
    return run_step(preset, spec, forward_env=("MARIN_PREFIX",))


@click.command()
@rl_build_options
def main() -> ArtifactStep:
    return experiment(resolve_version(ARM, None))


if __name__ == "__main__":
    main()
