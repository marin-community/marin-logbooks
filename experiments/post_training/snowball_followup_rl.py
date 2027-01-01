# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train the de-looped Snowball v0.25 checkpoint on the regional follow-up selection."""

import re
from dataclasses import replace

import click
from iris.cluster.client.job_info import get_job_info
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactHfModel
from skyrlrecipe import RecipePatch, sections
from skyrlrecipe.locality import RoleTopologyMode

from experiments.post_training import rl_compose
from experiments.post_training.rl_agentic_recipe import ROLLOUT_DEFAULT_LIMITS
from experiments.post_training.rl_presets import BatchMix, Evaluation, Preset, Training
from experiments.post_training.snowball_followup_data import (
    BATCH_SHARES,
    PROMPT_GROUPS,
    PUBLIC_JUDGE_ENDPOINT,
    PUBLIC_JUDGE_MODEL,
    REGION,
    SEED,
    TRAINING_UPDATES,
    VALIDATION_QUOTAS,
)
from experiments.post_training.snowball_rl import _HELD_OUT_SAMPLING, _PACKED_TRAIN_LONG_RECIPE, _TRAIN_LONG

CLUSTER = "cw-us-east-08a"
EVALUATE_EVERY = 5
TRIAL_MACHINE = {
    "network": "deny",
    "cpus": 2,
    "memory_mb": 4096,
    "storage_mb": 6144,
    "gpus": 0,
    "startup_timeout": 600,
    "cleanup_timeout": 60,
}


def build_preset(model: ArtifactHfModel, *, smoke: bool, machine_slots: int, output_root: str) -> Preset:
    """Resolve the production recipe and its scale-only smoke."""
    recipe = _PACKED_TRAIN_LONG_RECIPE
    assert isinstance(recipe.layout.workload, Training)
    context = recipe.config.context_budget
    assert context is not None
    plan = replace(
        recipe.layout.workload.plan,
        policy_num_nodes=8,
        policy_num_gpus_per_node=4,
        num_inference_engines=2,
        inference_engine_data_parallel_size=4,
        inference_engine_expert_parallel_size=4,
        train_batch_size=12 if smoke else PROMPT_GROUPS,
        policy_mini_batch_size=12 if smoke else PROMPT_GROUPS,
        n_samples_per_prompt=2 if smoke else 8,
        entrypoint="taskcompendium",
    )
    layout = replace(
        recipe.layout,
        name="east-08a-nvlink",
        workload=Training(plan),
        cluster=CLUSTER,
        host_cpu=48,
        host_memory="750GB",
        host_disk="1TB",
        gpu_variant="GB200",
        priority="batch",
        job_timeout_seconds=24 * 3600,
        role_topology=RoleTopologyMode.NVLINK_DOMAIN,
    )
    config = recipe.config.merge(
        ROLLOUT_DEFAULT_LIMITS,
        RecipePatch(
            context_budget=context.replace(
                request_window_tokens=131_072,
                max_new_tokens_per_turn=16_384,
                max_turns=128,
            ),
            trainer=sections.Trainer(
                logger=("console", "records"),
                rollout_spans=False,
                policy_train_spans=False,
                dump_grader_report=False,
                rollout_buffer=sections.RolloutBuffer(max_in_flight=12 if smoke else PROMPT_GROUPS),
            ),
            generator=sections.Generator(
                max_num_seqs=64,
                chat_template_kwargs={"enable_thinking": True},
                sampling_params=sections.SamplingParams(temperature=0.7),
            ),
            trajectory_runner=sections.TrajectoryRunner(max_concurrent_training_machine_tasks=machine_slots),
            environment=sections.Environment(
                task_sessions={
                    "factory_order": ["daytona", "iris", "shellsim"],
                    "daytona": {"api_key_env": "DAYTONA_RL_API_KEY", "image_build": "declarative"},
                    "iris": {"cluster": CLUSTER},
                    "remote_judge": {
                        "base_url": PUBLIC_JUDGE_ENDPOINT,
                        "api_key_env": "TOGETHER_API_KEY",
                        "models": [PUBLIC_JUDGE_MODEL],
                    },
                    "task_spec": {
                        "task_machine_by_backend": {"iris": TRIAL_MACHINE},
                        "verifier_machine": TRIAL_MACHINE,
                    },
                }
            ),
        ),
    )
    steps = 1 if smoke else TRAINING_UPDATES
    cadence = 1 if smoke else EVALUATE_EVERY
    evaluation = Evaluation(
        "curriculum",
        "validation",
        _HELD_OUT_SAMPLING,
        source="tasks",
        sample=12 if smoke else sum(VALIDATION_QUOTAS.values()),
        every=cadence,
    )
    return replace(
        _TRAIN_LONG,
        name="snowball-v025-followup",
        seed=SEED,
        updates=steps,
        measured=range(1, steps + 1),
        model=model,
        default_draft=None,
        optional_drafts=(),
        held_out_tasks=None,
        evaluations=(evaluation,),
        recipe=replace(recipe, config=config, layout=layout),
        batch_mix=BatchMix(BATCH_SHARES),
        checkpoint_every=cadence,
        keep_every=steps,
        output_root=output_root,
        retention=replace(_TRAIN_LONG.retention, checkpoints_in_run_output=True, temporary_in_run_output=True),
        budget=f"{steps} RL updates",
    )


def regional_path(value: str, *, private: bool) -> str:
    if not value.startswith(REGION) or (private and "/private/" not in value):
        raise click.BadParameter("use an East 08A S3 artifact under its required access scope")
    return value.rstrip("/")


@click.command()
@click.option("--selection", required=True)
@click.option("--selection-version", required=True)
@click.option("--initializer", required=True)
@click.option("--initializer-sha256", required=True)
@click.option("--private-output-root", required=True)
@click.option("--machine-slots", required=True, type=click.IntRange(min=1, max=500))
@click.option("--smoke", is_flag=True)
@rl_build_options
def main(
    selection: str,
    selection_version: str,
    initializer: str,
    initializer_sha256: str,
    private_output_root: str,
    machine_slots: int,
    smoke: bool,
) -> ArtifactStep:
    if get_job_info() is None:
        raise click.UsageError("Run this launcher from the East 08A Iris coordinator")
    if not re.fullmatch(r"[0-9a-f]{64}", initializer_sha256):
        raise click.BadParameter("initializer SHA-256 must identify a verified HF export")
    source = ArtifactStep.adopt(
        f"models/snowball-v025-delooped-{initializer_sha256}",
        "2027.01.01",
        regional_path(initializer, private=False),
        read_only=True,
    )
    model = ArtifactHfModel(source, relative_path="")
    tasks = ArtifactStep.adopt(
        "rl-data/task-selection/snowball-v025-followup",
        selection_version,
        regional_path(selection, private=True),
        read_only=True,
    )
    preset = build_preset(
        model,
        smoke=smoke,
        machine_slots=machine_slots,
        output_root=regional_path(private_output_root, private=True),
    )
    name = f"checkpoints/snowball-v025-followup/{'smoke' if smoke else 'train'}"
    spec = rl_compose.run_spec(preset, name=name, tasks=tasks, model_family="snowball")
    return rl_compose.run_step(preset, replace(spec, version=resolve_version(name, None)))


if __name__ == "__main__":
    main()
