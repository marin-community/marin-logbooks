# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball H100 pilot for marin-community/marin-logbooks#163."""

from dataclasses import replace

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactDataSource, ArtifactHfModel, SkyRLGenerationPlan, SkyRLSpec, SkyRLTopology
from skyrlrecipe import RecipePatch, SkyRLRecipe, sections

from experiments.models import ModelConfig, download_model
from experiments.post_training.hierarchy163.data import N_CASES, ORDERED_ARMS, SWEEP, build_data
from experiments.post_training.rl_compose import _training_config, run_step, selection_artifact
from experiments.post_training.rl_presets import NO_DRAFT, Generation, Preset
from experiments.post_training.snowball_rl import EVALUATIONS, SNOWBALL

PROGRESS_SAMPLERS = {"L": "progress", "LC": "progress-per-token", "LA": "progress-per-token"}
ANCHORED_MIX = {
    "aligned": 0.65,
    "conflict": 0.10,
    "goal": 0.10,
    "two_choice": 0.03,
    "after": 0.02,
    "before": 0.02,
    "persistent": 0.02,
    "plain": 0.02,
    "revision": 0.02,
    "update": 0.02,
}
POOL_VERSION = "2026.12.21.4"
EVAL_ROWS = N_CASES * 6
QWEN_ID = "Qwen/Qwen3.6-35B-A3B"
QWEN_REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"


def qwen_evaluation() -> Preset:
    """Reuse the generation-only evaluation with the pinned Qwen chat model and tokenizer."""
    preset = SNOWBALL.by_name["eval-short"]
    model = ArtifactHfModel(
        step=download_model(ModelConfig(QWEN_ID, QWEN_REVISION)),
        tokenizer_uri=QWEN_ID,
        tokenizer_revision=QWEN_REVISION,
        relative_path="",
    )
    plan = SkyRLGenerationPlan(
        gpus_per_node=8,
        num_inference_engines=4,
        inference_engine_tensor_parallel_size=2,
        inference_engine_pipeline_parallel_size=1,
        inference_engine_data_parallel_size=1,
        inference_engine_expert_parallel_size=1,
        n_samples_per_prompt=1,
    )
    layout = replace(preset.recipe.layout, workload=Generation(plan))
    config = preset.recipe.config.merge(
        RecipePatch(
            generator=sections.Generator(
                chat_template_kwargs={"enable_thinking": True},
                engine_init_kwargs={"tool_parser": "qwen3_coder"},
                weight_sync_transport="broadcast",
                max_num_seqs=128,
            )
        )
    )
    return replace(preset, model=model, default_draft=None, recipe=replace(preset.recipe, layout=layout, config=config))


@click.command()
@click.option("--arm", required=True, type=click.Choice([*"ABCDEFQTU", *SWEEP, *ORDERED_ARMS, *PROGRESS_SAMPLERS]))
@click.option("--smoke", is_flag=True)
@rl_build_options
def main(arm: str, smoke: bool) -> ArtifactStep:
    """Use the published Snowball layouts with an arm-specific training file and fixed validation."""
    baseline = arm in ("A", "Q")
    if smoke and baseline:
        raise click.UsageError("The smoke test needs a training arm")
    preset = qwen_evaluation() if arm == "Q" else SNOWBALL.by_name["eval-short" if baseline else "data-medium"]
    if smoke:
        preset = preset.with_updates(2)
    layout = preset.recipe.layout
    workload = layout.workload
    plan = workload.plan
    name = f"checkpoints/ih163/{arm.lower()}" + ("-smoke" if smoke else "")
    version = resolve_version(name, None)
    reuse_pool = arm == "U" or arm in PROGRESS_SAMPLERS
    data_arm = "T" if reuse_pool else {"Q": "F"}.get(arm, arm)
    data_version = POOL_VERSION if reuse_pool else version
    data = apply(f"datasets/ih163/{data_arm.lower()}", build_data, version=data_version, arm=data_arm, output=OUT)
    primary = replace(EVALUATIONS["eval_lite"], name="hierarchy", file="validation")
    if data_arm in SWEEP or data_arm == "T":
        primary = replace(primary, every=(preset.updates + 1) // 2)
    reference = EVALUATIONS["eval_lite_100"]
    profiles = {reference.name: reference.profile.replace(schedule=workload.additional_schedule)}
    panel = selection_artifact(preset.held_out_tasks)
    additional = [(reference.name, (ArtifactDataSource(panel, relative_path=f"{reference.file}.parquet"),))]
    if arm in ORDERED_ARMS:
        primary = replace(primary, every=1 if smoke else 6, at_start=True)
        profiles["swap"] = primary.profile.replace(schedule="every_evaluation")
        additional.append(("swap", (ArtifactDataSource(data, relative_path="swap.parquet"),)))
    if data_arm in ("F", "T") or data_arm in SWEEP or arm in ORDERED_ARMS:
        profiles["order"] = primary.profile.replace(schedule=workload.additional_schedule)
        additional.append(("order", (ArtifactDataSource(data, relative_path="order.parquet"),)))
    if arm == "A":
        screen = EVALUATIONS["screen_256x4"]
        profiles["screen"] = screen.profile.replace(schedule=workload.additional_schedule)
        additional.append(("screen", (ArtifactDataSource(data, relative_path="screen.parquet"),)))
    config = _training_config(preset, (), preset.model, NO_DRAFT)
    if arm in ORDERED_ARMS:
        config = config.merge(RecipePatch(data=sections.Data(shuffle=False)))
    elif arm in PROGRESS_SAMPLERS:
        sampling = sections.Sampling(
            kind=PROGRESS_SAMPLERS[arm],
            progress_block_steps=1 if smoke else 5,
            progress_base_weights=ANCHORED_MIX if arm == "LA" else {},
            progress_base_mass=0.8 if arm == "LA" else 0.5,
        )
        config = config.merge(RecipePatch(data=sections.Data(sampling=sampling)))
    elif data_arm == "T":
        kind = "grade-uniform" if arm == "U" else "thompson"
        config = config.merge(
            RecipePatch(data=sections.Data(sampling=sections.Sampling(kind=kind, epsilon=0.2, decay=0.95)))
        )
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
