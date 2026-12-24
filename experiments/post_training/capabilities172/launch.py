# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice short-answer reasoning on Snowball v0.1 for marin-logbooks #172."""

from dataclasses import replace

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactDataSource, ArtifactHfModel, SkyRLSpec, SkyRLTopology
from skyrlrecipe import ContextBudget, RecipePatch, SkyRLRecipe, sections

from experiments.models import ModelConfig, download_model
from experiments.post_training.capabilities172.materialize import (
    ARMS,
    SMOKE_ROWS,
    VALIDATION_BUDGET,
    VALIDATION_ROWS,
    PracticeArm,
    build_data,
)
from experiments.post_training.rl_compose import _training_config, run_step
from experiments.post_training.rl_presets import NO_DRAFT, Preset, Training
from experiments.post_training.snowball_rl import _CPU_OPTIMIZER_OFFLOAD, EVALUATIONS, P40, SNOWBALL

MODEL_ID = "open-athena/Marin-Snowball-67B-A2B-v0.1"
REVISION = "adc0078a19a4383bc998fcdb43867b3360baf5f3"
RENO_CLUSTER = SNOWBALL.by_name["train-long-rno2a"].recipe.layout.cluster
TRAINING_CLUSTERS = (P40.cluster, RENO_CLUSTER)
FULL_UPDATES = 25
SMOKE_UPDATES = 2
REFERENCE_NODES = 2


def training_preset(smoke: bool, training_cluster: str, treatment: PracticeArm) -> Preset:
    """Keep one rollout node and assign the requested policy and reference workers."""
    base = SNOWBALL.by_name["data-medium"].with_updates(SMOKE_UPDATES if smoke else FULL_UPDATES)
    model = ArtifactHfModel(
        step=download_model(ModelConfig(MODEL_ID, REVISION)),
        tokenizer_uri=MODEL_ID,
        tokenizer_revision=REVISION,
        relative_path="",
    )
    if training_cluster not in TRAINING_CLUSTERS:
        raise ValueError(f"Unverified Snowball placement {training_cluster}")
    layout = replace(base.recipe.layout, priority="batch", cluster=training_cluster)
    config = base.recipe.config
    if treatment.policy_gpus == 16:
        # Use the optimizer offload from Snowball's 16-GPU policy while keeping one rollout node.
        assert isinstance(layout.workload, Training)
        plan = layout.workload.plan
        policy_nodes = treatment.policy_gpus // plan.policy_num_gpus_per_node
        layout = replace(
            layout,
            name="p16-r8",
            workload=replace(layout.workload, plan=replace(plan, policy_num_nodes=policy_nodes)),
        )
        config = config.merge(_CPU_OPTIMIZER_OFFLOAD)
    if treatment.reference_kl is not None:
        # Policy and reference together exhausted GPU memory before the first update.
        assert isinstance(layout.workload, Training)
        plan = replace(layout.workload.plan, reference_num_nodes=REFERENCE_NODES)
        layout = replace(layout, workload=replace(layout.workload, plan=plan))
    return replace(
        base,
        seed=treatment.trainer_seed,
        recipe=replace(base.recipe, layout=layout, config=config),
        model=model,
        default_draft=None,
        checkpoints="latest",
        checkpoint_every=base.updates,
        export="latest",
        retention=replace(base.retention, checkpoints_in_run_output=True),
    )


def recipe(preset: Preset, smoke: bool, treatment: PracticeArm) -> SkyRLRecipe:
    """Train on four draws at temperature one and evaluate one greedy first reply."""
    workload = preset.recipe.layout.workload
    inherited = EVALUATIONS["eval_lite"].profile
    assert inherited.sampling_params is not None
    budget = treatment.training_budget
    sampling = inherited.sampling_params.replace(max_generate_length=VALIDATION_BUDGET.max_completion_tokens)
    primary = replace(
        EVALUATIONS["eval_lite"],
        name="capabilities",
        file="validation",
        every=1 if smoke else 12,
        at_start=True,
        profile=inherited.replace(sampling_params=sampling),
    )
    count = SMOKE_ROWS if smoke else VALIDATION_ROWS
    config = _training_config(preset, (), preset.model, NO_DRAFT)
    _, in_flight = workload.batch_parameters(config)
    if treatment.learning_rate is not None:
        policy = sections.Policy(optimizer_config=sections.PolicyOptimizerConfig(lr=treatment.learning_rate))
        config = config.merge(RecipePatch(trainer=sections.Trainer(policy=policy)))
    if treatment.reference_kl is not None:
        algorithm = sections.Algorithm(use_kl_loss=True, kl_loss_coef=treatment.reference_kl)
        config = config.merge(RecipePatch(trainer=sections.Trainer(algorithm=algorithm)))
    patch = RecipePatch(
        context_budget=ContextBudget(
            request_window_tokens=budget.max_request_tokens,
            max_new_tokens_per_turn=budget.max_completion_tokens,
            max_turns=1,
        ),
        data=sections.Data(shuffle=False),
        trainer=sections.Trainer(
            project_name="marin-snowball-rl",
            logger=("console", "records"),
            resume_mode="none",
            rollout_buffer=sections.RolloutBuffer(max_in_flight=in_flight),
            eval_num_prompts=None,
            dump_eval_results=True,
            callbacks=workload.callbacks(preset, primary, {}, count, None),
            algorithm=sections.Algorithm(
                rloo_n_filter_zero_reward_groups=False, loss_reduction=treatment.loss_reduction
            ),
        ),
        generator=sections.Generator(
            chat_template_kwargs={"enable_thinking": True},
            eval_n_samples_per_prompt=primary.answers,
            eval_sampling_params=sampling,
            trajectory_reward_shaping=sections.TrajectoryRewardShaping(
                enabled=False, reasoning_span=sections.ReasoningSpan(penalty=0.0)
            ),
        ),
    )
    return SkyRLRecipe.from_document(config.merge(patch).merge(workload.evaluation_patch(count)).to_skyrl())


def experiment(
    arm: str, smoke: bool, version: str | None = None, *, training_cluster: str = P40.cluster
) -> ArtifactStep:
    """Create independent training and validation artifacts for a named run."""
    if arm not in ARMS:
        raise ValueError(arm)
    slug = arm + ("-smoke" if smoke else "")
    name = f"checkpoints/ih172/{slug}"
    version = resolve_version(name, version)
    data = apply(f"datasets/ih172/{slug}", build_data, version=version, arm=arm, smoke=smoke, output=OUT)
    preset = training_preset(smoke, training_cluster, ARMS[arm])
    layout = preset.recipe.layout
    workload = layout.workload
    plan = workload.plan
    config = recipe(preset, smoke, ARMS[arm])
    spec = SkyRLSpec(
        name=name,
        version=version,
        model=preset.model,
        config_yaml=yaml.safe_dump(config.to_skyrl(), sort_keys=False),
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
@click.option("--arm", required=True, type=click.Choice(tuple(ARMS)))
@click.option("--smoke", is_flag=True)
@click.option("--training-cluster", type=click.Choice(TRAINING_CLUSTERS), default=P40.cluster, show_default=True)
@rl_build_options
def main(arm: str, smoke: bool, training_cluster: str) -> ArtifactStep:
    """Compare direct practice with practice under varied instruction roles."""
    return experiment(arm, smoke, training_cluster=training_cluster)


if __name__ == "__main__":
    main()
