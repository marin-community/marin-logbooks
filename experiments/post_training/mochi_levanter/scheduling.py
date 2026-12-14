# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched rolling runs for Big Mochi. See marin-logbooks #142 for the run matrix and decisions."""

from dataclasses import replace
from fractions import Fraction

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import SkyRLRun, SkyRLSpec, skyrl_step
from skyrlrecipe import RecipePatch, sections

from experiments.post_training.mochi_levanter.launch import Mode, Workload, execution
from experiments.post_training.mochi_levanter.qualification import Backend, Rollouts, matched_preset
from experiments.post_training.mochi_levanter.rollout_selection import scratch_prefix, single_turn
from experiments.post_training.mochi_rl import _AGENTIC_LIMITS, _BIG_MOCHI, _BIG_MOCHI_BATCH_MIX
from experiments.post_training.rl_agentic_recipe import IMAGE_SANDBOX_DEPLOYMENT, agentic_preset
from experiments.post_training.rl_compose import run_spec
from experiments.post_training.rl_presets import BatchMix, Preset, Training

SINGLE = {"goedel": 6, "if_calendar": 5, "ifeval": 5, "polaris": 7, "reasoning_gym": 5, "stem_mcqa_rima": 4}
SINGLE_MIX = BatchMix({k: Fraction(v, 32) for k, v in SINGLE.items()})


def scheduling_preset(
    *, racks: int, updates: int, refill: str, age: int, top_k: int, mixed: bool, screen: bool, machine_slots: int
) -> Preset:
    preset = matched_preset(Backend.LEVANTER, updates, racks=3, rollouts=Rollouts.PIPELINED, score_top_k=top_k)
    layout = _BIG_MOCHI.rack_recipes[racks].layout
    assert isinstance(layout.workload, Training)
    assert isinstance(preset.recipe.layout.workload, Training)
    plan = replace(layout.workload.plan, entrypoint=preset.recipe.layout.workload.plan.entrypoint)
    layout = replace(layout, workload=Training(plan))
    (evaluation,) = preset.evaluations
    if mixed:
        preset = agentic_preset(preset, name=preset.name, limits=_AGENTIC_LIMITS)
    by_dataset = {"PrincetonPLI/Goedel-Prover-V3-train": {"max_tokens": 32_768}}
    if mixed:
        by_dataset["smartie-calibforge-rebuilt"] = {
            "max_turns": 128,
            "total_turn_timeout": 45 * 60,
            "attempt_timeout": 60 * 60,
        }
    patch = RecipePatch(
        trainer=sections.Trainer(
            # Two screens lost the vLLM pool to TCPStore bind errors. Keep the same startup deadline.
            model_load_retry=sections.ModelLoadRetry(max_retries=0 if screen else 2),
            rollout_buffer=sections.RolloutBuffer(
                max_in_flight=4 * plan.train_batch_size,
                max_staleness_steps=age,
                batch_policy="rolling",
                dispatch_batches=8,
                refill=refill,
                max_stale_retries=1,
            ),
        ),
        generator=sections.Generator(gpu_memory_utilization=0.80),
        environment=sections.Environment(task_sessions={"task_spec": {"by_dataset": by_dataset}}),
        trajectory_runner=sections.TrajectoryRunner(
            max_concurrent_training_machine_tasks=machine_slots if mixed else None
        ),
    )
    # Goedel uses a Linux image to grade proofs, even when every task has one model turn.
    config = preset.recipe.config if mixed else preset.recipe.config.merge(IMAGE_SANDBOX_DEPLOYMENT)
    if not mixed:
        # A wave of short updates can push SkyRL's adaptive deadline below one long proof.
        config = config.merge(
            RecipePatch(
                trainer=sections.Trainer(
                    algorithm=sections.Algorithm(group_admission=sections.GroupAdmission(stall_timeout=1800))
                )
            )
        )
    config = config.merge(patch)
    return replace(
        preset,
        recipe=replace(preset.recipe, layout=layout, config=config),
        tasks=_BIG_MOCHI.tasks,
        tasks_input="optional",
        batch_mix=_BIG_MOCHI_BATCH_MIX if mixed else SINGLE_MIX,
        checkpoint_evaluation=(),
        then=None,
        checkpoints="latest" if mixed else "none",
        checkpoint_every=updates // 2 if mixed else None,
        evaluations=() if screen else (replace(evaluation, at_start=True, every=updates // 2),),
    )


def scheduling_spec(name: str, version: str, **settings) -> SkyRLSpec:
    preset = scheduling_preset(**settings)
    spec = run_spec(preset, name=name, tasks=None if settings["mixed"] else single_turn())
    config = RecipePatch.from_document(yaml.safe_load(spec.config_yaml)).merge(
        RecipePatch(
            trainer=sections.Trainer(placement=sections.Placement(policy_strict_spread_pg=True)),
            extra_env={"MOCHI_SCHEDULING_TRACE": f"{scratch_prefix()}/rl/mochi-scheduling-traces/{version}"},
        )
    )
    return replace(
        spec,
        version=version,
        config_yaml=yaml.safe_dump(config.to_skyrl(), sort_keys=False),
        prepared_task_cache_dir=f"{scratch_prefix()}/prepared-tasks",
    )


@click.command(help=__doc__)
@click.option("--racks", type=click.Choice((3, 10)), default=3)
@click.option("--updates", type=click.IntRange(2, 64), required=True)
@click.option("--refill", type=click.Choice(("group", "prefetch", "completion")), required=True)
@click.option("--age", type=click.Choice((8, 16, 32)), default=8)
@click.option("--top-k", type=click.Choice((0, 8)), default=0)
@click.option("--mixed", is_flag=True)
@click.option("--screen", is_flag=True)
@click.option("--machine-slots", type=click.IntRange(32, 256), default=256)
@click.option("--tier", type=click.Choice(("interactive", "production")), required=True)
@click.option("--hours", type=click.IntRange(1, 14), required=True)
@rl_build_options
def main(
    racks: int,
    updates: int,
    refill: str,
    age: int,
    top_k: int,
    mixed: bool,
    screen: bool,
    machine_slots: int,
    tier: str,
    hours: int,
) -> ArtifactStep[SkyRLRun]:
    if racks == 10 and (not mixed or tier != "production"):
        raise click.UsageError("The ten-rack run requires the mixed panel and production priority")
    if screen and (mixed or age != 8 or top_k):
        raise click.UsageError("Screens use the six families, age 8 and no centering")
    label = "screen" if screen else "mixed" if mixed else "single"
    name = f"rl/mochi-levanter/da9-{label}-{racks}r-{refill}-a{age}-k{top_k}-{updates}"
    version = resolve_version(name, None)
    spec = scheduling_spec(
        name,
        version,
        racks=racks,
        updates=updates,
        refill=refill,
        age=age,
        top_k=top_k,
        mixed=mixed,
        screen=screen,
        machine_slots=machine_slots,
    )
    base = execution(Mode.TRAIN, Workload.AGENTIC_ROLLING if mixed else Workload.SINGLE_TURN)
    base = replace(
        base,
        priority=tier,
        coordinator_timeout_hours=hours + 1,
        job_timeout_seconds=hours * 3600,
        required_env_vars=("DAYTONA_RL_API_KEY",),
    )
    step = skyrl_step(spec, base, export_hf=False)
    prefix = scratch_prefix()
    output = step.path()
    context = StepContext.for_run(output, prefix, deps=step.deps, runtime_args=step.runtime_args)
    resolved = step.build_config(context)
    paths = resolved.output
    launch = yaml.safe_load(resolved.launch_config_yaml)
    destinations = (
        output,
        paths.checkpoint_root,
        paths.export_root,
        paths.trace_jobs_root,
        paths.attempts_root,
        paths.resolved_config_uri,
        paths.terminal_manifest_uri,
        launch["runtime"]["task_env"]["MOCHI_SCHEDULING_TRACE"],
        launch["artifacts"]["prepared_task_cache_dir"],
    )
    for uri in destinations:
        if not uri.startswith((prefix + "/", "s3://marin-us-east-08a/tmp/ttl=3d/skyrl/")):
            raise ValueError(f"Output lacks a scratch lifecycle rule: {uri}")
        click.echo(f"Checked disposable destination {uri}")
    return step


if __name__ == "__main__":
    main()
