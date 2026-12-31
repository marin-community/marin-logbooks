# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use the #163 artifact workflow to train v0.25 on authorized revisions."""

from dataclasses import replace

import click
import yaml
from iris.rpc import job_pb2
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    IRIS_HUB_CLUSTER_CONFIG,
    ArtifactDataSource,
    ArtifactHfModel,
    IrisSkyRLExecution,
    SkyRLSpec,
    SkyRLTopology,
    skyrl_step,
)
from skyrlrecipe import ContextBudget, RecipePatch, SkyRLRecipe, sections

from experiments.models import ModelConfig, download_model
from experiments.post_training.instructions233 import collect, curve, rehearsal
from experiments.post_training.rl_compose import _training_config, cluster_config_path
from experiments.post_training.rl_presets import NO_DRAFT, Training
from experiments.post_training.snowball_rl import EVALUATIONS, SNOWBALL

REPLY_LIMIT = 2048
CURVE_PERIODS = 3
ACTION_TURNS = 4


@click.command()
@click.option("--smoke", is_flag=True)
@click.option("--mix", type=click.Choice([m.value for m in rehearsal.Mix]), default="rehearsal")
@click.option("--cluster", type=click.Choice(["cw-us-east-02a", "cw-rno2a"]), default="cw-us-east-02a")
@rl_build_options
def main(smoke: bool, mix: str, cluster: str) -> ArtifactStep:
    """Measure a learning curve in memory or train and export the final policy."""
    name = f"checkpoints/ih233/{mix}" + ("-smoke" if smoke else "")
    version = resolve_version(name, None)
    model_id, revision = collect.MODELS["snowball"].split("@")
    model = ArtifactHfModel(
        step=download_model(ModelConfig(model_id, revision)),
        tokenizer_uri=model_id,
        tokenizer_revision=revision,
        relative_path="",
    )
    preset = SNOWBALL.by_name["data-medium"]
    layout = replace(preset.recipe.layout, priority="interactive", cluster=cluster)
    workload = layout.workload
    assert isinstance(workload, Training)
    plan = workload.plan
    study = rehearsal.Mix(mix)
    period = 2 if smoke else preset.updates
    steps = period * CURVE_PERIODS if study.learning_curve and not smoke else period
    preset = replace(
        preset.with_updates(steps),
        recipe=replace(preset.recipe, layout=layout),
        model=model,
        default_draft=None,
        checkpoints="none" if study.learning_curve else "latest",
        checkpoint_every=None if study.learning_curve else steps,
        retention=replace(preset.retention, resume_checkpoint_count=1),
        export="none" if study.learning_curve else "latest",
    )
    data = apply(f"datasets/ih233/{mix}", rehearsal.build_data, version=version, output=OUT, mix=study)
    reference = EVALUATIONS["eval_lite"]
    sampling = reference.profile.sampling_params.replace(max_generate_length=REPLY_LIMIT)
    primary = replace(
        reference,
        name="practice",
        file="validation",
        every=period,
        at_start=True,
        profile=reference.profile.replace(sampling_params=sampling),
    )
    size = curve.SAMPLES if study.learning_curve else rehearsal.PROBE_PAIRS * 4
    config = _training_config(preset, (), model, NO_DRAFT)
    if study.action_probes:
        size = len(curve.with_actions()) + (len(curve.aligned()) if study.path_probes else 0)
        config = config.merge(
            RecipePatch(
                environment=sections.Environment(
                    task_sessions={
                        "factory_order": ["shellsim"],
                        "task_spec": {"session": {"max_turns": ACTION_TURNS}},
                    }
                )
            )
        )
    _, in_flight = workload.batch_parameters(config)
    config = config.merge(
        RecipePatch(
            context_budget=ContextBudget(
                request_window_tokens=8192,
                max_new_tokens_per_turn=REPLY_LIMIT,
                max_turns=ACTION_TURNS if study.action_probes else 1,
            ),
            trainer=sections.Trainer(
                project_name="marin-snowball-rl",
                logger=("console", "records"),
                rollout_buffer=sections.RolloutBuffer(max_in_flight=in_flight),
                eval_num_prompts=None,
                dump_eval_results=True,
                callbacks=workload.callbacks(preset, primary, {}, size, None),
                algorithm=sections.Algorithm(rloo_n_filter_zero_reward_groups=False),
            ),
            generator=sections.Generator(
                chat_template_kwargs={"enable_thinking": study != rehearsal.Mix.CONCISE},
                eval_n_samples_per_prompt=primary.answers,
                eval_sampling_params=sampling,
            ),
        )
    ).merge(workload.evaluation_patch(size))
    spec = SkyRLSpec(
        name=name,
        version=version,
        model=model,
        config_yaml=yaml.safe_dump(SkyRLRecipe.from_document(config.to_skyrl()).to_skyrl(), sort_keys=False),
        train_data=workload.training_data(data),
        validation_data=(ArtifactDataSource(data, relative_path="validation.parquet"),),
        topology=SkyRLTopology(
            num_nodes=plan.num_nodes, gpus_per_node=plan.gpus_per_node, gpu_variant=layout.gpu_variant, role_plan=plan
        ),
        retention=preset.retention,
        seed=preset.seed,
    )
    # The generic preset runner requires W&B. These records-only runs use public weights.
    execution = IrisSkyRLExecution(
        cluster=layout.cluster,
        cluster_config=cluster_config_path(layout.cluster),
        cpu=layout.host_cpu,
        memory=layout.host_memory,
        disk=layout.host_disk,
        priority=layout.priority,
        max_retries=0,
        target_cluster=layout.cluster,
        parent_cluster_config=IRIS_HUB_CLUSTER_CONFIG,
        coordinator_timeout_hours=layout.coordinator_timeout_hours,
        job_timeout_seconds=layout.job_timeout_seconds,
        wandb_entity=preset.wandb_entity,
        required_env_vars=("MARIN_PREFIX",),
        container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
        role_topology=layout.role_topology,
    )
    return skyrl_step(spec, execution, export_hf=preset.export == "latest")


if __name__ == "__main__":
    main()
