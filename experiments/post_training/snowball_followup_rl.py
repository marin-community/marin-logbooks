# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train the de-looped Snowball v0.25 checkpoint on the regional follow-up selection."""

import hashlib
import json
import re
from dataclasses import replace

import click
from iris.cluster.client.job_info import get_job_info
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactHfModel, SkyRLGenerationPlan
from rigging.filesystem.storage_path import StoragePath
from rigging.task_errors import ENVIRONMENT_START_TIMEOUT_ERROR, TRIAL_TIMEOUT_ERROR, VERIFIER_RUNTIME_ERROR
from skyrlrecipe import ContextBudget, RecipePatch, sections
from skyrlrecipe.locality import RoleTopologyMode

from experiments.post_training import rl_compose
from experiments.post_training.mismatch_probe.launch import ProbeSettings, probe_patch
from experiments.post_training.rl_agentic_recipe import ROLLOUT_DEFAULT_LIMITS
from experiments.post_training.rl_presets import BatchMix, Evaluation, Generation, Preset, Training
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
from experiments.post_training.task_sets import task_set_ref
from vendor.skyrl.marinskyrl.h3_orth_contract import H3_ORTH_EXPORT_MANIFEST, H3_ORTH_SIDECAR, H3_ORTH_VLLM_WORKER
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME

CLUSTER = "cw-us-east-08a"
EVALUATE_EVERY = 5
AGENTIC_TURN_LIMIT = 128
IRIS_SANDBOX_STARTUP_TIMEOUT = 30 * 60
REALIF_ATTEMPT_TIMEOUT = 90 * 60
GROUP_ADMISSION_TIMEOUT = 100 * 60
TRIAL_MACHINE = {
    "network": "deny",
    "cpus": 2,
    "memory_mb": 4096,
    "storage_mb": 6144,
    "gpus": 0,
    "startup_timeout": IRIS_SANDBOX_STARTUP_TIMEOUT,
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
                max_turns=AGENTIC_TURN_LIMIT,
            ),
            trainer=sections.Trainer(
                logger=("console", "records"),
                rollout_spans=False,
                policy_train_spans=False,
                dump_grader_report=False,
                algorithm=sections.Algorithm(
                    group_admission=sections.GroupAdmission(stall_timeout=GROUP_ADMISSION_TIMEOUT)
                ),
                policy=sections.Policy(
                    megatron_config=sections.PolicyMegatronConfig(transformer_config_kwargs={"grug_h3_orth": True})
                ),
                ref=sections.Ref(
                    megatron_config=sections.RefMegatronConfig(transformer_config_kwargs={"grug_h3_orth": True})
                ),
                rollout_buffer=sections.RolloutBuffer(max_in_flight=12 if smoke else PROMPT_GROUPS),
            ),
            generator=sections.Generator(
                max_num_seqs=64,
                engine_init_kwargs={"worker_cls": H3_ORTH_VLLM_WORKER},
                chat_template_kwargs={"enable_thinking": True},
                sampling_params=sections.SamplingParams(temperature=0.7),
                error_handling=sections.ErrorHandling(
                    enable_error_classification=True,
                    default_error_treatment="mask",
                    mask_exceptions=(
                        "TaskMachineError",
                        ENVIRONMENT_START_TIMEOUT_ERROR,
                        VERIFIER_RUNTIME_ERROR,
                        TRIAL_TIMEOUT_ERROR,
                    ),
                ),
            ),
            trajectory_runner=sections.TrajectoryRunner(max_concurrent_training_machine_tasks=machine_slots),
            environment=sections.Environment(
                task_sessions={
                    "factory_order": ["daytona", "iris", "shellsim"],
                    "daytona": {"api_key_env": "DAYTONA_RL_API_KEY", "image_build": "snapshot", "ttl_minutes": 60},
                    # In-region workers already have the sandbox controller address and a task token.
                    "iris": {"scheduling_timeout": IRIS_SANDBOX_STARTUP_TIMEOUT},
                    "remote_judge": {
                        "base_url": PUBLIC_JUDGE_ENDPOINT,
                        "api_key_env": "TOGETHER_API_KEY",
                        "models": [PUBLIC_JUDGE_MODEL],
                    },
                    "task_spec": {
                        "session": {"max_turns": AGENTIC_TURN_LIMIT},
                        "by_family": {
                            family: {"session": {"attempt_timeout": REALIF_ATTEMPT_TIMEOUT}}
                            for family in BATCH_SHARES
                            if family.startswith("realif-")
                        },
                        "task_machine": {"startup_timeout": None},
                        "task_machine_by_backend": {"iris": TRIAL_MACHINE},
                        "verifier_machine": {**TRIAL_MACHINE, "startup_timeout": 600},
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


def parity_preset(preset: Preset, output_root: str) -> Preset:
    """Apply the existing r14 frozen-token probe to the Snowball policy."""
    layout = preset.recipe.layout
    assert isinstance(layout.workload, Training)
    plan = replace(
        layout.workload.plan,
        entrypoint="standard",
        num_inference_engines=1,
        train_batch_size=8,
        policy_mini_batch_size=8,
        n_samples_per_prompt=2,
    )
    probe = probe_patch(
        ProbeSettings(
            seed=17,
            prompt_count=4,
            samples_per_prompt=2,
            updates=0,
            keep_fraction=1.0,
            cache_mode="off",
            reuse_probe=None,
            resume_path=None,
            extra_trainer_modes=("router_replay",),
        )
    ).to_skyrl()
    probe["trainer"]["mismatch_probe"]["archive_uri"] = f"{output_root}/parity-archive"
    probe["trainer"]["mismatch_probe"]["prompts"]["grade_responses"] = False
    for key in ("ckpt_interval", "hf_save_interval"):
        probe["trainer"].pop(key, None)
    assert preset.recipe.config.context_budget is not None
    config = preset.recipe.config.merge(
        RecipePatch.from_document(probe),
        RecipePatch(
            context_budget=ContextBudget(
                request_window_tokens=preset.recipe.config.context_budget.request_window_tokens,
                max_new_tokens_per_turn=512,
                max_turns=1,
            ),
            environment=sections.Environment(task_sessions={"task_spec": {"session": {"max_turns": 1}}}),
            trainer=sections.Trainer(
                eval_before_train=False,
                rollout_buffer=sections.RolloutBuffer(
                    max_staleness_steps=0, dispatch_batches=1, max_in_flight=64, batch_policy="full_batch"
                ),
            ),
        ),
    )
    return replace(
        preset,
        name="snowball-v025-h3-parity",
        seed=17,
        recipe=replace(preset.recipe, layout=replace(layout, workload=Training(plan)), config=config),
        held_out_tasks=task_set_ref("eval-lite", "eval_lite"),
        evaluations=(Evaluation("eval_lite_100", "validation", _HELD_OUT_SAMPLING, source="held_out", every=1),),
        batch_mix=None,
        checkpoints="none",
        checkpoint_every=None,
        keep_every=None,
        export="none",
    )


def sandbox_proof_preset(preset: Preset) -> Preset:
    """Exercise the production task and verifier routing on one inference host."""
    generation = Generation(
        SkyRLGenerationPlan(
            gpus_per_node=4,
            num_inference_engines=1,
            inference_engine_tensor_parallel_size=1,
            inference_engine_pipeline_parallel_size=1,
            inference_engine_data_parallel_size=4,
            inference_engine_expert_parallel_size=4,
            n_samples_per_prompt=1,
        )
    )
    layout = replace(preset.recipe.layout, workload=generation, role_topology=None)
    return replace(
        preset,
        name="snowball-v025-sandbox-proof",
        updates=0,
        measured=range(1),
        recipe=replace(preset.recipe, layout=layout),
        batch_mix=None,
        evaluations=(Evaluation("sandbox_proof", "validation", _HELD_OUT_SAMPLING, source="tasks"),),
        checkpoints="none",
        checkpoint_every=None,
        keep_every=None,
        export="none",
    )


def verify_hook(initializer: str, expected: str) -> str:
    """Validate the exact exported companion before submitting accelerator work."""
    export = StoragePath(initializer)
    manifest = json.loads((export / H3_ORTH_EXPORT_MANIFEST).read_text())["companion_runtime_hook"]
    filename = H3_ORTH_SIDECAR
    if manifest != {"filename": filename, "sha256": expected}:
        raise ValueError("Snowball initializer does not pin the requested H3-orth sidecar")
    if hashlib.sha256((export / filename).read_bytes()).hexdigest() != expected:
        raise ValueError("The Snowball H3-orth sidecar failed its pinned SHA-256")
    return hashlib.sha256((export / MODEL_MANIFEST_FILENAME).read_bytes()).hexdigest()


def regional_path(value: str, *, private: bool) -> str:
    if not value.startswith(REGION) or (private and "/private/" not in value):
        raise click.BadParameter("use an East 08A S3 artifact under its required access scope")
    return value.rstrip("/")


@click.command()
@click.option("--selection", required=True)
@click.option("--selection-version", required=True)
@click.option("--initializer", required=True)
@click.option("--initializer-sha256", required=True)
@click.option("--hook-sha256", required=True)
@click.option("--parity", is_flag=True)
@click.option("--parity-receipt")
@click.option("--private-output-root", required=True)
@click.option("--machine-slots", required=True, type=click.IntRange(min=1, max=500))
@click.option("--smoke", is_flag=True)
@click.option("--sandbox-proof", is_flag=True, help="Run only the approved sandbox proof selection.")
@click.option("--resume", help="Immutable production run reference NAME@VERSION:STEP.")
@rl_build_options
def main(
    selection: str,
    selection_version: str,
    initializer: str,
    initializer_sha256: str,
    hook_sha256: str,
    parity: bool,
    parity_receipt: str | None,
    private_output_root: str,
    machine_slots: int,
    smoke: bool,
    sandbox_proof: bool,
    resume: str | None,
) -> ArtifactStep:
    if get_job_info() is None:
        raise click.UsageError("Run this launcher from the East 08A Iris coordinator")
    if not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in (initializer_sha256, hook_sha256)):
        raise click.BadParameter("The initializer and hook require verified SHA-256 digests")
    if sum((smoke, parity, sandbox_proof)) > 1:
        raise click.UsageError("Choose one of parity, production smoke, and sandbox proof")
    initializer = regional_path(initializer, private=False)
    if verify_hook(initializer, hook_sha256) != initializer_sha256:
        raise click.BadParameter("The Snowball initializer manifest failed its SHA-256")
    if not parity:
        if parity_receipt is None:
            raise click.UsageError("Supply a verified update-zero parity receipt before training")
        receipt = json.loads(StoragePath(regional_path(parity_receipt, private=True)).read_text())
        if (
            receipt.get("passed") is not True
            or receipt.get("hook_sha256") != hook_sha256
            or receipt.get("model_sha256") != initializer_sha256
        ):
            raise click.BadParameter("Parity did not pass with this exact checkpoint and H3-orth sidecar")
    source = ArtifactStep.adopt(
        f"models/snowball-v025-delooped-{initializer_sha256}",
        "2027.01.01",
        initializer,
        read_only=True,
    )
    model = ArtifactHfModel(source, relative_path="")
    selection_name = "snowball-v025-sandbox-proof" if sandbox_proof else "snowball-v025-followup"
    tasks = ArtifactStep.adopt(
        f"rl-data/task-selection/{selection_name}",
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
    stage = "train"
    if parity:
        stage = "parity"
    elif smoke:
        stage = "smoke"
    elif sandbox_proof:
        stage = "sandbox-proof"
        preset = sandbox_proof_preset(preset)
    name = f"checkpoints/snowball-v025-followup/{stage}"
    if parity:
        preset = parity_preset(preset, regional_path(private_output_root, private=True))
    starting_checkpoint = None
    if resume is not None:
        if stage != "train" or resume.rpartition("@")[0] != name:
            raise click.BadParameter(
                "Resume from a saved checkpoint of a production Snowball run", param_hint="--resume"
            )
        starting_checkpoint = rl_compose.recovery_checkpoint(resume, preset=preset)
        if starting_checkpoint.model is None or starting_checkpoint.model.uri.rstrip("/") != initializer:
            raise click.BadParameter(
                "The resume checkpoint must use the parity-qualified initializer", param_hint="--resume"
            )
    spec = rl_compose.run_spec(preset, name=name, tasks=tasks, resume=starting_checkpoint, model_family="snowball")
    spec = replace(spec, version=resolve_version(name, None))
    if parity:
        spec = replace(spec, train_data=spec.validation_data)
    return rl_compose.run_step(preset, spec, container_profile=None)


if __name__ == "__main__":
    main()
