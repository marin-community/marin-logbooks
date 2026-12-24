# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replay direct 65K Harrier assignments on CPU from the sample's local length_stats.json.

    uv run python -m logbooks.169-mochiko-context.mix_audit --stats scratch/mix169/length_stats.json
    uv run python -m logbooks.169-mochiko-context.mix_audit --stats scratch/mix169/length_stats.json \
        --sizes d768 d1024 --weights 16 --curriculum 128 256

Each JSON line describes the original interleaved run, optionally including both matched
permutations. Long means source documents strictly over 65,536 tokens. A row can cross a
document boundary. The estimated share adds unsplit tiny cells at their metadata fractions.
Repeated rows count additional visits to a virtual source slot inside this extension after
simulated epoch slicing. Distinct slots can share content or overlap pretraining.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import numpy as np
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.length_bucket import LENGTH_STATS_FILE
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep.harrier_long_context_mix import harrier_long_context_data_config, read_length_tokens
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, lce_continuation
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import ladder_schedule

from .curriculum import Curriculum, Order, OrderedMixture, assignments
from .train import HANDOFF_DATA_SEED, SAMPLE, LongMix, _extension_layout, weight_sample

SIZES = ("d768", "d1024", "d1536", "d2048")


@dataclass(frozen=True)
class Exposure:
    rows: int
    long_rows: int
    unsplit_rows: int
    estimated_long_share: float
    repeat_rows: int
    repeat_long_rows: int


def exposure(mix: MixtureDataset, lengths: np.ndarray, long_share: np.ndarray, rows: int) -> Exposure:
    """Count distinct finite stream slots after Levanter wraps a shuffled partial block."""
    blocks, rem = divmod(rows, mix.block_size)
    counts = mix.sequence_counts_before_block(blocks)
    complete = np.array([counts[name] for name in mix.dataset_index], dtype=np.int64)
    visits = complete.copy()
    unique = np.minimum(complete, lengths)
    if rem:
        packed = assignments(mix, rows - rem, rows)
        source = packed >> 16
        slot = (complete[source] + (packed & 0xFFFF)) % lengths[source]
        # All slots below complete[source] have already appeared. A partial block can
        # wrap even when it draws fewer rows than the available length in that stream.
        unseen = slot >= complete[source]
        n = len(complete)
        new = np.unique(slot[unseen] * n + source[unseen])
        visits += np.bincount(source, minlength=n)
        unique += np.bincount(new % n, minlength=n)
    repeated = visits - unique
    long = np.array([name.endswith("/long") for name in mix.dataset_index])
    unsplit = np.array(["/" not in name for name in mix.dataset_index])
    return Exposure(
        rows,
        int(visits @ long),
        int(visits @ unsplit),
        float(visits @ long_share / rows),
        int(repeated.sum()),
        int(repeated @ long),
    )


def report(stats: Path, size: str, weight: float, updates: list[int], interval: tuple[int, int] | None) -> dict:
    """Build training weights locally and replace every source reader with an empty dataset."""
    if stats.name != LENGTH_STATS_FILE:
        raise ValueError(f"Expected the local {LENGTH_STATS_FILE}")
    path = str(stats.resolve().parent)
    lengths = read_length_tokens(path)
    schedule = ladder_schedule(_extension_layout(size, LCE_65K, None).rung)
    start, seq = schedule.steps, LCE_65K.seq_len
    batch = schedule.tokens_per_step // seq
    continuation = lce_continuation(start, LCE_65K)
    duration = continuation.stop_step - start
    if min(updates) <= 0 or max(updates) > duration or (interval and interval[1] > duration):
        raise ValueError(f"Budget must be within the {duration} direct updates for {size}")
    base = harrier_long_context_data_config(
        ctx=StepContext.for_fingerprint(), start_step=start, max_seq_len=seq, validation=(), stats_path=path, store=path
    )
    data = weight_sample(base, schedule, LCE_65K, LongMix(weight), lengths)
    assert data.experiment_budget is not None and data.target_budget is not None
    ratio = data.experiment_budget / data.target_budget
    stages = data._training_weights(seq)
    assert isinstance(stages, list) and len(stages) == 1 and stages[0][0] == 0
    weights = stages[0][1]
    key, _ = jax.random.split(jax.random.PRNGKey(HANDOFF_DATA_SEED))
    mix = MixtureDataset(
        datasets={name: ListAsyncDataset([]) for name in weights},
        weights=weights,
        block_size=data.mixture_block_size,
        key=key,
    )
    supply, shares = [], []
    for name in mix.dataset_index:
        cell, _, bucket = name.partition("/")
        short, long = lengths[cell]
        tokens = {"long": long, "short": short, "": short + long}[bucket]
        supply.append(int((tokens // seq) * ratio))
        shares.append(long / tokens if not bucket else float(bucket == "long"))
    available, fraction = np.array(supply), np.array(shares)
    if np.any(available <= 0):
        raise ValueError("An active virtual stream is empty after slicing")
    optimizer = replace(schedule.optimizer, schedule_extension=continuation.schedule_extension)
    rate = optimizer.lr_scheduler(start)
    return dict(
        size=size,
        sample_version=SAMPLE.version,
        stats_sha256=hashlib.sha256(stats.read_bytes()).hexdigest(),
        seed=HANDOFF_DATA_SEED,
        weight=weight,
        steps_4k=start,
        direct_updates=duration,
        tokens_per_step=schedule.tokens_per_step,
        peak=optimizer.learning_rate,
        adam_peak=optimizer.adam_lr,
        simulated_fraction=ratio,
        nominal_long_share=float(np.dot([weights[name] for name in mix.dataset_index], fraction)),
        block=asdict(exposure(mix, available, fraction, mix.block_size)),
        interleaved={
            u: dict(
                **asdict(exposure(mix, available, fraction, batch * u)),
                last_rate_over_peak=float(rate(start + u - 1)) / optimizer.learning_rate,
                fraction_of_direct_budget=u / duration,
            )
            for u in updates
        },
        curriculum=(
            [asdict(OrderedMixture(mix, Curriculum(order, *interval), batch).audit) for order in Order]
            if interval
            else []
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=SIZES)
    parser.add_argument("--weights", nargs="+", type=float, default=[4, 8, 16, 32, 64])
    parser.add_argument("--updates", nargs="+", type=int, default=[128, 256, 768, 2048])
    parser.add_argument("--curriculum", nargs=2, type=int, metavar=("RESTORE", "STOP"))
    args = parser.parse_args()
    if args.curriculum and args.weights != [16]:
        parser.error("--curriculum requires --weights 16")
    interval = tuple(args.curriculum) if args.curriculum else None
    with jax.default_device(jax.devices("cpu")[0]):
        for size in args.sizes:
            for weight in args.weights:
                print(json.dumps(report(args.stats, size, weight, args.updates, interval), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
