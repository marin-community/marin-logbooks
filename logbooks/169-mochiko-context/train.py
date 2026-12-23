# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train equal-token Mochiko extensions on the d2048 Harrier sample.

Run on the US-EAST-02A Marin prefix. Omit --run for a plan. From the repository root

    uv run python -m logbooks.169-mochiko-context.train --version 2026.12.23 \
        --size d512 --phase 16k --updates 256 --at-update 32 --at-update 128 \
        --long-weight 16 --wandb-mode offline

The 16K and 65K arms start from the published 4K and 16K checkpoints respectively. Compare
--long-weight 1 and 16 with identical schedules, stream construction, data seed and token budgets.
All arms restart the shuffled cooldown stream at the handoff. Paired evaluation runs separately.
"""

import dataclasses
import math

import click
from levanter.data.text.datasets import LengthSkewDatasetComponent, LmDataConfig
from levanter.tracker.wandb import WandbConfig
from marin.execution.build_context import resolve_version
from marin.execution.fingerprint import canonical_json, fingerprint_hash
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe.launch_datakit_moe_mix import _simulated_epoching_budgets
from experiments.grug.moe_hero_ep.harrier_long_context_mix import (
    _COOLDOWN_WEIGHTS,
    harrier_long_context_data_config,
    read_length_tokens,
)
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import TOTAL_TOKENS
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import (
    LCE_16K,
    LCE_65K,
    LCEPhase,
    build_h100_ladder_lce_run,
    lce_continuation,
)
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100_LADDER_SIZES,
    LadderSchedule,
    final_checkpoint_path,
    ladder_layout,
    ladder_schedule,
)
from experiments.grug.moe_hero_ep.mochiko import MOCHIKO_LAYOUTS, MOCHIKO_MIXTURE_SWITCH_FRACTION, mochiko_stages
from experiments.grug.moe_hero_ep.train import HERO_TERMINATION_GRACE_SECONDS, GrugRunConfig

PUBLISHED_PREFIX = "s3://marin-us-east-02a/marin"
# The d2048 recipe at f37fbcfec5 selects 20 evenly spaced shards per Harrier cell.
SAMPLE_FRACTION = 20 / 384
SAMPLE = ArtifactStep.adopt(
    "grug/mochiko/harrier-d2048-sample",
    "2026.12.15",
    source=f"{PUBLISHED_PREFIX}/grug/mochiko/harrier-d2048-sample/2026.12.15",
    read_only=True,
)
# Dominant cluster topics in docs/reports/hero-mixture-log.md. These buckets contain mixed sources.
CODE_CLUSTERS = ("c14", "c28", "c32")
AGENT_CLUSTER = "c13"
PHASES = {"16k": LCE_16K, "65k": LCE_65K}


@dataclasses.dataclass(frozen=True)
class LongMix:
    long_weight: float
    code_weight: float = 1.0
    agent_weight: float = 1.0

    def __post_init__(self):
        for weight in (self.long_weight, self.code_weight, self.agent_weight):
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Sampling multipliers must be finite and positive")

    def cell_weight(self, cell: str, weight: float) -> float:
        if cell.startswith(CODE_CLUSTERS):
            return weight * self.code_weight
        if cell.startswith(AGENT_CLUSTER):
            return weight * self.agent_weight
        return weight


def sampled_data(ctx: StepContext, *, schedule: LadderSchedule, phase: LCEPhase, mix: LongMix) -> LmDataConfig:
    """Preserve the simulated epoch budget and adjust length sampling within each cooldown cell."""
    store = ctx.artifact_path(SAMPLE)
    stats_path = prefix_join(store, "length-stats")
    base = harrier_long_context_data_config(
        ctx=ctx,
        start_step=lce_continuation(schedule.steps, phase).start_step,
        max_seq_len=phase.seq_len,
        validation=(),
        stats_path=stats_path,
        store=store,
    )
    # Scale the reference corpus, keeping the full rung budget even for a short prefix of the phase.
    target, experiment = _simulated_epoching_budgets(
        total_steps=schedule.steps,
        batch_size=schedule.tokens_per_step // phase.seq_len,
        max_seq_len=phase.seq_len,
        target_budget=round(TOTAL_TOKENS * SAMPLE_FRACTION),
        enable_simulated_epoching=schedule.simulated_epoching,
    )
    min_sequences = math.ceil(target / experiment) if target is not None and experiment is not None else 1
    lengths = {} if ctx.is_fingerprint else read_length_tokens(stats_path)
    components = dict(base.components)
    weights = {cell: mix.cell_weight(cell, weight) for cell, weight in _COOLDOWN_WEIGHTS.items()}
    for cell in weights:
        component = components[cell]
        assert isinstance(component, LengthSkewDatasetComponent)
        # Epoch slicing rounds each virtual stream down. Keep tiny cells intact in both arms so their
        # token budget survives even when one of their two streams would have zero sequences.
        if not ctx.is_fingerprint and min(lengths[cell]) // phase.seq_len < min_sequences:
            components[cell] = component.child
        else:
            components[cell] = dataclasses.replace(component, long_weight=mix.long_weight)
    total = sum(weights.values())
    return dataclasses.replace(
        base,
        components=components,
        train_weights=[(0, {cell: w / total for cell, w in weights.items()})],
        target_budget=target,
        experiment_budget=experiment,
    )


def pilot(
    size: str,
    *,
    phase: str,
    updates: int,
    mix: LongMix,
    at_update: tuple[int, ...] = (),
    data_seed: int | None = None,
    wandb_mode: str = "online",
    version: str | None = None,
) -> ArtifactStep[HeroThroughputResult]:
    """Bind the published model, optimizer and layout to a read-only subset of Harrier."""
    layouts = MOCHIKO_LAYOUTS[size]
    layout, parent = {"16k": (layouts.ctx16k, "ctx4k"), "65k": (layouts.ctx65k, "ctx16k")}[phase]
    target_phase = PHASES[phase]
    schedule = ladder_schedule(ladder_layout(size, nodes=layout.nodes, context_axis_size=layout.context_axis_size).rung)
    continuation = lce_continuation(schedule.steps, target_phase)
    start = continuation.start_step
    if not 0 < updates <= continuation.stop_step - start:
        raise ValueError(f"{size} supports 1 to {continuation.stop_step - start} updates at {phase}")
    saves = sorted(set(at_update))
    if any(n <= 0 or n >= updates for n in saves):
        raise ValueError("Intermediate saves must fall strictly between the handoff and the final update")

    original = mochiko_stages(size, stop_after=parent)[-1]
    source = ArtifactStep.adopt(
        original.name, original.version, original.path(PUBLISHED_PREFIX), kind=HeroThroughputResult, read_only=True
    )
    name = f"cg169-{size}-{phase}-x{mix.long_weight:g}-{updates}"
    version = resolve_version(f"grug/{name}", version)
    identity = fingerprint_hash(
        canonical_json((version, original.version, SAMPLE.version, mix, data_seed, saves, wandb_mode))
    )
    stage = build_h100_ladder_lce_run(
        run_id=f"{name}-{identity}",
        size=size,
        phase=target_phase,
        initialize_from=source,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        nodes=layout.nodes,
        context_axis_size=layout.context_axis_size,
        version=version,
    )
    # Read just the ladder recipe. This avoids resolving its retired store and validation artifacts.
    template: GrugRunConfig = stage.build_config(StepContext.for_fingerprint(stage.runtime_args.keys(), stage.deps))

    def build_config(ctx: StepContext) -> GrugRunConfig:
        # Levanter saves at absolute multiples. Each interval ends on its one requested checkpoint.
        keep = [{"every": start + offset, "until": start + offset} for offset in saves]
        trainer = template.trainer.trainer
        assert isinstance(trainer.tracker, WandbConfig)
        tracker = dataclasses.replace(
            trainer.tracker, mode=wandb_mode, group="mochiko-context-169", replicate_path=ctx.output_path
        )
        checkpointer = dataclasses.replace(
            trainer.checkpointer,
            base_path=prefix_join(ctx.output_path, "checkpoints"),
            temporary_base_path=temporary_checkpoint_base_path(ctx.output_path),
            keep=keep,
        )
        resume_paths = checkpoint_resume_paths(ctx.output_path)
        resume_paths.append(final_checkpoint_path(ctx.artifact_path(source), start))
        trainer = dataclasses.replace(
            trainer, tracker=tracker, checkpointer=checkpointer, load_checkpoint_path=resume_paths
        )
        return dataclasses.replace(
            template,
            trainer=dataclasses.replace(template.trainer, trainer=trainer, data_seed=data_seed),
            data=sampled_data(ctx, schedule=schedule, phase=target_phase, mix=mix),
            resources=ctx.runtime_arg("train_resources"),
            termination_grace_seconds=None if ctx.is_fingerprint else HERO_TERMINATION_GRACE_SECONDS,
            stop_after_steps=start + updates,
            eval=None,
        )

    handle = dataclasses.replace(stage, deps=(source, SAMPLE), build_config=build_config)
    click.echo(f"Start at {final_checkpoint_path(source.path(PUBLISHED_PREFIX), start)}")
    click.echo(f"Train {updates * schedule.tokens_per_step:,} tokens and save under {handle.name}/{version}")
    click.echo(f"Permanent steps {[start + offset for offset in [*saves, updates]]}")
    return handle


@click.command()
@click.option("--size", type=click.Choice(H100_LADDER_SIZES), required=True)
@click.option("--phase", type=click.Choice(tuple(PHASES)), default="16k", show_default=True)
@click.option("--updates", type=click.IntRange(min=1), required=True)
@click.option("--at-update", type=int, multiple=True, help="Save after N extension updates. Repeatable.")
@click.option("--data-seed", type=click.IntRange(min=0), help="Override the training data shuffle seed.")
@click.option(
    "--long-weight", type=float, required=True, help="Weight tokens in documents over 65,536 within each cell."
)
@click.option("--code-weight", type=float, default=1.0, help="Relative weight of code and software clusters.")
@click.option("--agent-weight", type=float, default=1.0, help="Relative weight of the agent transcript cluster.")
@click.option("--wandb-mode", type=click.Choice(("online", "offline")), default="online", show_default=True)
@build_options
def main(
    size: str,
    phase: str,
    updates: int,
    at_update: tuple[int, ...],
    data_seed: int | None,
    long_weight: float,
    code_weight: float,
    agent_weight: float,
    wandb_mode: str,
) -> ArtifactStep[HeroThroughputResult]:
    return pilot(
        size,
        phase=phase,
        updates=updates,
        mix=LongMix(long_weight, code_weight, agent_weight),
        at_update=at_update,
        data_seed=data_seed,
        wandb_mode=wandb_mode,
    )


if __name__ == "__main__":
    main()
