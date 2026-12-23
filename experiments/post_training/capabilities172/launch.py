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
from experiments.post_training.capabilities172.materialize import ARMS, SMOKE_ROWS, VALIDATION_ROWS, build_data
from experiments.post_training.rl_compose import _training_config, run_step
from experiments.post_training.rl_presets import NO_DRAFT, Preset
from experiments.post_training.snowball_rl import EVALUATIONS, P40, SNOWBALL

MODEL_ID = "open-athena/Marin-Snowball-67B-A2B-v0.1"
REVISION = "adc0078a19a4383bc998fcdb43867b3360baf5f3"
REPLY_TOKENS = 1024
PROMPT_TOKENS = 1024
FULL_UPDATES = 25
SMOKE_UPDATES = 2


def training_preset(smoke: bool) -> Preset:
    """Run the published 40-GPU Snowball layout from the measured v0.1 revision."""
    base = SNOWBALL.by_name["data-medium"].with_updates(SMOKE_UPDATES if smoke else FULL_UPDATES)
    model = ArtifactHfModel(
        step=download_model(ModelConfig(MODEL_ID, REVISION)),
        tokenizer_uri=MODEL_ID,
        tokenizer_revision=REVISION,
        relative_path="",
    )
    # Keep the smoke reproducible and place both full runs next to the checkpoint bucket.
    cluster = base.recipe.layout.cluster if smoke else P40.cluster
    layout = replace(base.recipe.layout, priority="batch", cluster=cluster)
    return replace(
        base,
        recipe=replace(base.recipe, layout=layout),
        model=model,
        default_draft=None,
        checkpoints="latest",
        checkpoint_every=base.updates,
        export="latest",
        retention=replace(base.retention, checkpoints_in_run_output=True),
    )


def recipe(preset: Preset, smoke: bool) -> SkyRLRecipe:
    """Train on four draws at temperature one and evaluate one greedy first reply."""
    workload = preset.recipe.layout.workload
    inherited = EVALUATIONS["eval_lite"].profile
    assert inherited.sampling_params is not None
    sampling = inherited.sampling_params.replace(max_generate_length=REPLY_TOKENS)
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
    patch = RecipePatch(
        context_budget=ContextBudget(
            request_window_tokens=PROMPT_TOKENS + REPLY_TOKENS, max_new_tokens_per_turn=REPLY_TOKENS, max_turns=1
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
            algorithm=sections.Algorithm(rloo_n_filter_zero_reward_groups=False),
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


def experiment(arm: str, smoke: bool, version: str | None = None) -> ArtifactStep:
    """Create independent training and validation artifacts for a named run."""
    if arm not in ARMS:
        raise ValueError(arm)
    slug = arm + ("-smoke" if smoke else "")
    name = f"checkpoints/ih172/{slug}"
    version = resolve_version(name, version)
    data = apply(f"datasets/ih172/{slug}", build_data, version=version, arm=arm, smoke=smoke, output=OUT)
    preset = replace(training_preset(smoke), seed=ARMS[arm].trainer_seed)
    layout = preset.recipe.layout
    workload = layout.workload
    plan = workload.plan
    config = recipe(preset, smoke)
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
@rl_build_options
def main(arm: str, smoke: bool) -> ArtifactStep:
    """Compare direct practice with practice under varied instruction roles."""
    return experiment(arm, smoke)


if __name__ == "__main__":
    main()
