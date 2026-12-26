# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Does a permutation preserve the source at each position in Levanter's mixture?"""

import asyncio
import dataclasses
import json
from collections import Counter

import jax
import jax.numpy as jnp
from haliax import Axis
from handoff import cases
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent
from levanter.data.text.examples import GrugLmExample
from levanter.schedule import BatchSchedule

from experiments.references.reference_training_pipeline import MixtureWeighting, store_mixture

SEEDS = (0, 1, 2)
MARKERS = {"c02q0": 2, "c07q0": 7}


async def source_trace(order: str, mode: MixtureWeighting, seed: int) -> list[int]:
    """Keep the adapter's order and weights. Substitute one constant example per source for cache I/O."""
    fixture = cases()["original" if order == "original" else "permuted"]
    if order == "canonical":
        fixture = fixture.model_copy(
            update={"buckets": sorted(fixture.buckets, key=lambda row: (row.cluster_id, row.quality_bucket))}
        )
    config = store_mixture(fixture, weighting=mode)
    components = {}
    for name in config.components:
        example = GrugLmExample(tokens=jnp.array([MARKERS[name], 0]), loss_weight=jnp.array([1.0, 0.0]))
        components[name] = DirectDatasetComponent(
            datasets={"train": ListAsyncDataset([example] * config.mixture_block_size)}
        )
    direct = dataclasses.replace(config, components=components, shuffle=False)
    mixture = direct.train_mixture(Axis("position", 2), BatchSchedule(8), key=jax.random.PRNGKey(seed))
    block = await mixture.get_batch(list(range(direct.mixture_block_size)))
    return [int(item.tokens[0]) for item in block]


async def compare(mode: MixtureWeighting, seed: int) -> dict[str, object]:
    """Use a repeated control, a reversed input and a sorted repair with the same key."""
    baseline = await source_trace("original", mode, seed)
    counts = Counter(baseline)
    changes = {}
    for order in ("original", "permuted", "canonical"):
        other = await source_trace(order, mode, seed)
        assert Counter(other) == counts
        changes[order] = sum(x != y for x, y in zip(baseline, other, strict=True))
    return {"weighting": mode.value, "seed": seed, "counts": dict(counts), "changed_positions": changes}


async def main() -> None:
    result = [await compare(mode, seed) for mode in MixtureWeighting for seed in SEEDS]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
