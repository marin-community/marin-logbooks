# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball H100 pilot for marin-community/marin-logbooks#163."""

from dataclasses import replace

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactDataSource, SkyRLSpec, SkyRLTopology
from skyrlrecipe import RecipePatch, SkyRLRecipe, sections

from experiments.post_training.hierarchy163.data import N_CASES, build_data
from experiments.post_training.rl_compose import _training_config, run_step, selection_artifact
from experiments.post_training.rl_presets import NO_DRAFT
from experiments.post_training.snowball_rl import EVALUATIONS, SNOWBALL

EVAL_ROWS = N_CASES * 6


@click.command()
@click.option("--arm", required=True, type=click.Choice(list("ABCDEF")))
@click.option("--smoke", is_flag=True)
@rl_build_options
def main(arm: str, smoke: bool) -> ArtifactStep:
    """Use the published Snowball layouts with an arm-specific training file and fixed validation."""
    baseline = arm == "A"
    if smoke and baseline:
        raise click.UsageError("The smoke test needs a training arm")
    preset = SNOWBALL.by_name["eval-short" if baseline else "data-medium"]
    if smoke:
        preset = preset.with_updates(2)
    layout = preset.recipe.layout
    workload = layout.workload
    plan = workload.plan
    name = f"checkpoints/ih163/{arm.lower()}" + ("-smoke" if smoke else "")
    version = resolve_version(name, None)
    data = apply(f"datasets/ih163/{arm.lower()}", build_data, version=version, arm=arm, output=OUT)
    primary = replace(EVALUATIONS["eval_lite"], name="hierarchy", file="validation")
    reference = EVALUATIONS["eval_lite_100"]
    profiles = {reference.name: reference.profile.replace(schedule=workload.additional_schedule)}
    panel = selection_artifact(preset.held_out_tasks)
    additional = [(reference.name, (ArtifactDataSource(panel, relative_path=f"{reference.file}.parquet"),))]
    if arm == "F":
        profiles["order"] = primary.profile.replace(schedule=workload.additional_schedule)
        additional.append(("order", (ArtifactDataSource(data, relative_path="order.parquet"),)))
    if baseline:
        screen = EVALUATIONS["screen_256x4"]
        profiles["screen"] = screen.profile.replace(schedule=workload.additional_schedule)
        additional.append(("screen", (ArtifactDataSource(data, relative_path="screen.parquet"),)))
    config = _training_config(preset, (), preset.model, NO_DRAFT)
    _, in_flight = workload.batch_parameters(config)
    config = config.merge(
        RecipePatch(
            trainer=sections.Trainer(
                project_name="marin-snowball-rl",
                logger=("console", "records"),
                rollout_buffer=sections.RolloutBuffer(max_in_flight=in_flight),
                eval_num_prompts=None,
                dump_eval_results=True,
                callbacks=workload.callbacks(preset, primary, profiles, EVAL_ROWS, None),
                algorithm=sections.Algorithm(rloo_n_filter_zero_reward_groups=False),
            ),
            generator=sections.Generator(
                eval_n_samples_per_prompt=primary.answers, eval_sampling_params=primary.profile.sampling_params
            ),
        )
    ).merge(workload.evaluation_patch(EVAL_ROWS))
    spec = SkyRLSpec(
        name=name,
        version=version,
        model=preset.model,
        config_yaml=yaml.safe_dump(SkyRLRecipe.from_document(config.to_skyrl()).to_skyrl(), sort_keys=False),
        train_data=workload.training_data(data),
        validation_data=(ArtifactDataSource(data, relative_path="validation.parquet"),),
        evaluation_data=tuple(additional),
        topology=SkyRLTopology(
            num_nodes=plan.num_nodes, gpus_per_node=plan.gpus_per_node, gpu_variant=layout.gpu_variant, role_plan=plan
        ),
        retention=preset.retention,
        seed=preset.seed,
    )
    return run_step(preset, spec, forward_env=("MARIN_PREFIX",))


if __name__ == "__main__":
    main()
