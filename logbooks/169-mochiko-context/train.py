# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train equal-token prefixes of the Mochiko 16K extension from published 4K checkpoints.

Run on the US-EAST-02A Marin prefix. Omit --run for a plan. For example, from the repository root

    uv run python -m logbooks.169-mochiko-context.train --version 2026.12.23 \
        --size d512 --updates 256 --at-update 32 --at-update 128 --long-weight 16

Omit --long-weight for the original 16K training stream. Compare 1 against 4 or 16 for the
effect of long-document sampling at fixed stream construction. Those arms all use the 262K
recipe's virtual buckets and start a new shuffle at the handoff. The published 16K schedule
continues unchanged even when stopping early. Paired evaluation runs separately on the saved states.
"""

import dataclasses
import math

import click
from levanter.data.text.datasets import DatasetComponent, LengthSkewDatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from marin.execution.build_context import resolve_version
from marin.execution.fingerprint import canonical_json, fingerprint_hash
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options

from experiments.grug.moe_hero_ep.harrier_length_stats import harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_long_context_mix import _COOLDOWN_WEIGHTS, harrier_long_context_data_config
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_16K, build_h100_ladder_lce_run, lce_continuation
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100_LADDER_SIZES,
    final_checkpoint_path,
    ladder_layout,
    ladder_schedule,
)
from experiments.grug.moe_hero_ep.mochiko import MOCHIKO_LAYOUTS, MOCHIKO_MIXTURE_SWITCH_FRACTION, mochiko_stages
from experiments.grug.moe_hero_ep.train import GrugRunConfig

PUBLISHED_PREFIX = "s3://marin-us-east-02a/marin"
# Dominant cluster topics in docs/reports/hero-mixture-log.md. These buckets contain mixed sources.
CODE_CLUSTERS = ("c14", "c28", "c32")
AGENT_CLUSTER = "c13"


@dataclasses.dataclass(frozen=True)
class LongMix:
    long_weight: float
    code_weight: float
    agent_weight: float
    extra_cache: tuple[str, float] | None

    def __post_init__(self):
        for weight in (self.long_weight, self.code_weight, self.agent_weight):
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Sampling multipliers must be finite and positive")
        if self.extra_cache is not None:
            uri, share = self.extra_cache
            if not uri or not 0 < share < 1:
                raise ValueError("Extra cache requires a URI and a token fraction strictly between 0 and 1")

    def cell_weight(self, cell: str, weight: float) -> float:
        if cell.startswith(CODE_CLUSTERS):
            return weight * self.code_weight
        if cell.startswith(AGENT_CLUSTER):
            return weight * self.agent_weight
        return weight


def long_data(
    ctx: StepContext,
    *,
    start: int,
    mix: LongMix,
    stats: ArtifactStep,
    extra: ArtifactStep | None,
) -> LmDataConfig:
    """Use Mochi's length buckets and preserve cooldown quality proportions within a topic."""
    base = harrier_long_context_data_config(
        ctx=ctx, start_step=start, max_seq_len=LCE_16K.seq_len, validation=(), stats_path=ctx.artifact_path(stats)
    )
    components = dict(base.components)
    weights = {cell: mix.cell_weight(cell, weight) for cell, weight in _COOLDOWN_WEIGHTS.items()}
    for cell in weights:
        component = components[cell]
        assert isinstance(component, LengthSkewDatasetComponent)
        components[cell] = dataclasses.replace(component, long_weight=mix.long_weight)
    if extra is not None:
        assert mix.extra_cache is not None
        _, share = mix.extra_cache
        components["extra"] = DatasetComponent(
            source=None, cache_dir=ctx.artifact_path(extra), format=TextLmDatasetFormat(), flat_cache=True
        )
        weights["extra"] = sum(weights.values()) * share / (1 - share)
    total = sum(weights.values())
    return dataclasses.replace(
        base, components=components, train_weights=[(0, {cell: w / total for cell, w in weights.items()})]
    )


def pilot(
    size: str,
    *,
    updates: int,
    at_update: tuple[int, ...] = (),
    mix: LongMix | None = None,
    data_seed: int | None = None,
    version: str | None = None,
) -> ArtifactStep[HeroThroughputResult]:
    """Build a 16K continuation with optional intermediate saves measured from the 4K handoff."""
    layout = MOCHIKO_LAYOUTS[size].ctx16k
    schedule = ladder_schedule(ladder_layout(size, nodes=layout.nodes, context_axis_size=layout.context_axis_size).rung)
    phase = lce_continuation(schedule.steps, LCE_16K)
    start = phase.start_step
    if not 0 < updates <= phase.stop_step - start:
        raise ValueError(f"{size} supports 1 to {phase.stop_step - start} updates at 16K")
    saves = sorted(set(at_update))
    if any(n <= 0 or n >= updates for n in saves):
        raise ValueError("Intermediate saves must fall strictly between the handoff and the final update")

    original = mochiko_stages(size, stop_after="ctx4k")[0]
    source = ArtifactStep.adopt(
        original.name, original.version, original.path(PUBLISHED_PREFIX), kind=HeroThroughputResult, read_only=True
    )
    arm = "standard" if mix is None else f"long{mix.long_weight:g}"
    name = f"cg169-{size}-{arm}-{updates}"
    version = resolve_version(f"grug/{name}", version)
    identity = fingerprint_hash(canonical_json((version, original.version, mix, data_seed, saves)))
    stage = build_h100_ladder_lce_run(
        run_id=f"{name}-{identity}",
        size=size,
        phase=LCE_16K,
        initialize_from=source,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        nodes=layout.nodes,
        context_axis_size=layout.context_axis_size,
        version=version,
    )
    stats = harrier_length_statistics()
    deps = list(stage.deps)
    extra = None
    if mix is not None:
        deps.append(stats)
        if mix.extra_cache is not None:
            uri, _ = mix.extra_cache
            extra = ArtifactStep.adopt(f"cg169/extra-{fingerprint_hash(uri)}", version, uri, read_only=True)
            deps.append(extra)

    def build_config(ctx: StepContext) -> GrugRunConfig:
        base: GrugRunConfig = stage.build_config(ctx)
        data = base.data if mix is None else long_data(ctx, start=start, mix=mix, stats=stats, extra=extra)
        # Levanter saves at absolute multiples. Each interval ends on its one requested checkpoint.
        keep = [{"every": start + offset, "until": start + offset} for offset in saves]
        trainer = base.trainer.trainer
        trainer = dataclasses.replace(trainer, checkpointer=dataclasses.replace(trainer.checkpointer, keep=keep))
        return dataclasses.replace(
            base,
            trainer=dataclasses.replace(base.trainer, trainer=trainer, data_seed=data_seed),
            data=data,
            stop_after_steps=start + updates,
            eval=None,
        )

    handle = dataclasses.replace(stage, deps=tuple(deps), build_config=build_config)
    click.echo(f"Start at {final_checkpoint_path(source.path(PUBLISHED_PREFIX), start)}")
    click.echo(f"Train {updates * schedule.tokens_per_step:,} tokens and save under {handle.name}/{version}")
    click.echo(f"Permanent steps {[start + offset for offset in [*saves, updates]]}")
    return handle


@click.command()
@click.option("--size", type=click.Choice(H100_LADDER_SIZES), required=True)
@click.option("--updates", type=click.IntRange(min=1), required=True)
@click.option("--at-update", type=int, multiple=True, help="Save after N extension updates. Repeatable.")
@click.option("--data-seed", type=click.IntRange(min=0), help="Override the training data shuffle seed.")
@click.option("--long-weight", type=float, help="Weight tokens in documents over 65,536 tokens within each cell.")
@click.option("--code-weight", type=float, default=1.0, help="Relative weight of code and software clusters.")
@click.option("--agent-weight", type=float, default=1.0, help="Relative weight of the agent transcript cluster.")
@click.option("--extra-cache", type=(str, float), help="Marin-tokenized flat TreeCache URI and target fraction.")
@build_options
def main(
    size: str,
    updates: int,
    at_update: tuple[int, ...],
    data_seed: int | None,
    long_weight: float | None,
    code_weight: float,
    agent_weight: float,
    extra_cache: tuple[str, float] | None,
) -> ArtifactStep[HeroThroughputResult]:
    mix = None
    if long_weight is not None:
        mix = LongMix(long_weight, code_weight, agent_weight, extra_cache)
    elif code_weight != 1 or agent_weight != 1 or extra_cache is not None:
        raise click.UsageError("Choose --long-weight 1 for unskewed Harrier buckets or a higher multiplier")
    return pilot(size, updates=updates, at_update=at_update, mix=mix, data_seed=data_seed)


if __name__ == "__main__":
    main()
