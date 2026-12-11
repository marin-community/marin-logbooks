# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the LR sweep's held-out loss set: every 10.05 SFT source by mix weight plus a Harrier replay slice.

Excludes every document that any Snowflake SFT run in the sweep or the pivot-ablation controls read. Each such run is
one mixture block with exact per-component counts, so a run reads component sequences perm(0..count-1). The script
replays the real ``LmDataConfig.train_sets`` shuffle and ``MixtureDataset`` assignment over stand-in datasets whose
items are ``(cache path, sequence index)``, then maps packed sequences to document ranges and flat replay sequences
to token windows.

Each row carries the cached ``input_ids`` exactly as stored (BOS and EOS included) next to decoded ``text``. The caches
store no loss mask, so rows have none.

Usage: python scratch_lrsweep/build_eval_set.py --out s3://.../docs_v4.jsonl
"""

import argparse
import asyncio
import collections
import dataclasses
import hashlib
import json
import logging
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import fsspec
import haliax as hax
import jax
import numpy as np
from levanter.data.dataset import AsyncDataset
from levanter.data.mixture import ConcatDataset, MixtureDataset
from levanter.data.text.datasets import (
    ConcatDatasetComponent,
    DatasetComponent,
    LmDataConfig,
    dataset_for_component,
)
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug_sft import special_token_lr
from experiments.grug_sft.ladder import OVERTRAINED_RUNGS, SFT_FRACTION, Stage, stage_plans
from experiments.grug_sft.snowflake_contam import PLATFORM_INPUTS, Platform
from experiments.grug_sft.snowflake_pivot import (
    COLD_BANK_ADAM_SFT_FRACTION,
    PIVOT_URL,
    Arm,
    baseline_counts,
    data_config,
)
from experiments.grug_sft.special_token_full_ab_grouped import MIX_PATH

logger = logging.getLogger(__name__)

CONTEXT = 262144
MIN_TOKENS, MAX_TOKENS = 300, CONTEXT
# Lengths reported for the eligible population, to show what the earlier serving caps cut.
LENGTH_THRESHOLDS = (16_384, 60_000, 131_072)
SFT_FLOOR_DOCS = 4
SFT_PROPORTIONAL_DOCS = 1400
REPLAY_DOCS = 250
BOS, EOS = 128000, 128001
SEED = "snowflake-lr-sweep-heldout-v3"


@dataclasses.dataclass(frozen=True)
class RunData:
    """One training run's data stream: its SFT share, mixture block (= all of its sequences), and trainer seed."""

    label: str
    sft_fraction: float
    steps: int
    seed: int


RUNS = [
    *(RunData(f"cold-bank-adam-{steps}", COLD_BANK_ADAM_SFT_FRACTION, steps, 0) for steps in (228, 321, 935, 2301)),
    RunData("lce-warm-228", SFT_FRACTION, 228, 0),
    *(RunData(f"lce-warm-240-seed{seed}", SFT_FRACTION, 240, seed) for seed in (0, 1, 2)),
]


class IndexDataset(AsyncDataset[tuple[str, int]]):
    """Stand-in for a component dataset: item ``i`` is ``(path, i)``."""

    def __init__(self, path: str, length: int):
        super().__init__()
        self.path = path
        self.length = length

    async def async_len(self) -> int:
        return self.length

    def is_finite(self) -> bool:
        return True

    async def get_batch(self, indices: Sequence[int]) -> Sequence[tuple[str, int]]:
        return [(self.path, int(i)) for i in indices]


@dataclasses.dataclass
class PackedStore:
    lengths: np.ndarray
    pack_starts: np.ndarray  # pack p holds documents pack_starts[p] .. pack_starts[p + 1] - 1


@dataclasses.dataclass
class FlatStore:
    cache: TreeCache
    sequences: int


def cache_path(component: DatasetComponent) -> str:
    assert component.cache_dir is not None
    return component.cache_dir if component.flat_cache else f"{component.cache_dir}/train"


def leaf_components(config: LmDataConfig) -> dict[str, DatasetComponent]:
    leaves = {}
    for component in config.components.values():
        children = component.children.values() if isinstance(component, ConcatDatasetComponent) else [component]
        for child in children:
            assert isinstance(child, DatasetComponent)
            leaves[cache_path(child)] = child
    return leaves


def load_store(path: str, component: DatasetComponent) -> PackedStore | FlatStore:
    cache = TreeCache.load(path, exemplar={"input_ids": np.zeros((0,), dtype=np.int32)})
    dataset = dataset_for_component(
        component, hax.Axis("position", CONTEXT), cache, eos_id=EOS, block_cross_document_attention=True
    )
    if component.flat_cache:
        return FlatStore(cache, len(dataset.as_sync_dataset()))
    packed = dataset.packed
    lengths = jax.tree.leaves(packed._lengths)[0].astype(np.int32)
    ranges = packed._pack_indices
    starts = np.array([r.start for r in ranges] + [ranges[-1].stop], dtype=np.int64)
    assert all(r.step == 1 for r in ranges) and np.all(starts[1:-1] == [r.stop for r in ranges[:-1]])
    logger.info("%s: %d documents in %d packs", path, len(lengths), len(ranges))
    return PackedStore(lengths, starts)


def consumed_sequences(run: RunData, stores: dict[str, PackedStore | FlatStore]) -> list[tuple[str, int]]:
    """The (cache path, component-local sequence) pairs ``run`` reads, from the real shuffle and mixture code."""
    inputs = PLATFORM_INPUTS[Platform.GPU]
    rung = OVERTRAINED_RUNGS[512]
    plan = dataclasses.replace(next(p for p in stage_plans(rung) if p.stage == Stage.SFT), steps=run.steps)
    config = data_config(Arm.CONTROL, inputs, plan, "heldout", PIVOT_URL, run.sft_fraction)
    block = run.steps * plan.batch
    assert config.mixture_block_size == block

    def length(component: DatasetComponent) -> int:
        store = stores[cache_path(component)]
        return store.sequences if isinstance(store, FlatStore) else len(store.pack_starts) - 1

    def stand_ins(self, caches, Pos, *, split):
        datasets = {}
        for name, component in self.components.items():
            if not self._has_nonzero_weight(name):
                continue
            if isinstance(component, ConcatDatasetComponent):
                datasets[name] = ConcatDataset(
                    {
                        child_name: IndexDataset(cache_path(child), length(child))
                        for child_name, child in component.children.items()
                    }
                )
            else:
                datasets[name] = IndexDataset(cache_path(component), length(component))
        return datasets

    original = LmDataConfig.build_token_datasets, LmDataConfig.build_caches
    LmDataConfig.build_token_datasets, LmDataConfig.build_caches = stand_ins, lambda self, split: {}
    try:
        # Mirrors special_token_train: data_key from the trainer seed, then build_train_dataset's split.
        data_key, _ = jax.random.split(jax.random.PRNGKey(run.seed), 2)
        mix_key, shuffle_key = jax.random.split(data_key)
        datasets = config.train_sets(hax.Axis("position", CONTEXT), key=shuffle_key, initial_batch_size=plan.batch)
    finally:
        LmDataConfig.build_token_datasets, LmDataConfig.build_caches = original
    mixture = MixtureDataset(
        datasets=datasets,
        weights=config.train_weights,
        stop_strategy=config.stop_strategy,
        key=mix_key,
        block_size=block,
    )
    items = asyncio.run(mixture.get_batch(list(range(block))))
    _, counts = baseline_counts(inputs, block // 2, run.sft_fraction)
    by_component = collections.Counter(mixture.dataset_index[i >> 16] for i in mixture._get_block(0))
    assert by_component == collections.Counter({name: 2 * count for name, count in counts.items()}), run
    assert len(set(items)) == block, f"{run.label} repeats a sequence"
    return items


def consumed_documents(
    items: list[tuple[str, int]], stores: dict[str, PackedStore | FlatStore]
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    docs: dict[str, set[int]] = collections.defaultdict(set)
    windows: dict[str, set[int]] = collections.defaultdict(set)
    for path, index in items:
        store = stores[path]
        if isinstance(store, FlatStore):
            windows[path].add(index)
        else:
            docs[path].update(range(int(store.pack_starts[index]), int(store.pack_starts[index + 1])))
    return docs, windows


def quotas(weights: dict[str, float], total: int, floor: int) -> dict[str, int]:
    """``floor`` docs per source plus ``total`` more apportioned by weight with largest remainders."""
    norm = sum(weights.values())
    targets = {name: total * weight / norm for name, weight in weights.items()}
    counts = {name: floor + int(target) for name, target in targets.items()}
    for name in sorted(targets, key=lambda n: targets[n] % 1, reverse=True)[
        : total + floor * len(weights) - sum(counts.values())
    ]:
        counts[name] += 1
    return counts


def decode(tokenizer, ids: np.ndarray) -> str:
    ids = ids.tolist()
    if ids and ids[0] == BOS:
        ids = ids[1:]
    if ids and ids[-1] == EOS:
        ids = ids[:-1]
    text = tokenizer.decode(ids)
    return text[:-1] if text.endswith(" ") else text


def length_profile(lengths: np.ndarray) -> dict[str, int]:
    eligible = lengths[lengths >= MIN_TOKENS]
    profile = {"eligible": len(eligible)}
    profile.update({f"over_{t}": int((eligible > t).sum()) for t in LENGTH_THRESHOLDS})
    return profile


def flat_document_ends(store: FlatStore) -> np.ndarray:
    """End token of every document in the cache's flat stream; document i starts at ends[i - 1] (0 for i = 0)."""
    offsets = store.cache._ensure_flat_field_offsets("input_ids")
    store.cache._flat_field_offsets.clear()
    return offsets[1:]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    configure_coreweave_s3()
    inputs = PLATFORM_INPUTS[Platform.GPU]
    special_token_lr.TOKENIZER = inputs.tokenizer
    tokenizer = load_tokenizer(inputs.tokenizer)

    manifest = json.loads(open(inputs.stores_manifest).read())
    allocations = json.loads(MIX_PATH.read_text())["allocations_tokens"]
    sft_paths = {name: f"{manifest[name]['cache_path']}/train" for name in allocations}
    replay = json.loads((MIX_PATH.parent / inputs.replay_file).read_text())
    replay_paths = {name: list(record["copies"]) for name, record in replay.items()}
    assert all(len(paths) == 1 for paths in replay_paths.values())

    # Every leaf cache any run reads: the union over configs (pooling differs with block size, leaves do not).
    leaves: dict[str, DatasetComponent] = {}
    rung = OVERTRAINED_RUNGS[512]
    for run in RUNS:
        plan = dataclasses.replace(next(p for p in stage_plans(rung) if p.stage == Stage.SFT), steps=run.steps)
        leaves.update(leaf_components(data_config(Arm.CONTROL, inputs, plan, "heldout", PIVOT_URL, run.sft_fraction)))
    assert set(sft_paths.values()) <= set(leaves), "an allocated source has no training component"
    with ThreadPoolExecutor(args.workers) as pool:
        stores = dict(zip(leaves, pool.map(lambda p: load_store(p, leaves[p]), leaves)))

    used_docs: dict[str, set[int]] = collections.defaultdict(set)
    used_windows: dict[str, set[int]] = collections.defaultdict(set)
    run_stats = {}
    for run in RUNS:
        items = consumed_sequences(run, stores)
        docs, windows = consumed_documents(items, stores)
        for path, ids in docs.items():
            used_docs[path] |= ids
        for path, ids in windows.items():
            used_windows[path] |= ids
        run_stats[run.label] = {"sequences": len(items), "sft_documents": sum(map(len, docs.values()))}
        logger.info("%s: %s", run.label, run_stats[run.label])

    out = fsspec.open(args.out, "w").open()
    rows = []  # row metadata only; ids and text stream to ``out``
    length_table = {}

    def emit(row: dict, ids: np.ndarray) -> None:
        out.write(
            json.dumps({**row, "text": decode(tokenizer, ids), "input_ids": ids.tolist()}, ensure_ascii=False) + "\n"
        )
        rows.append(row)

    sft_weights = {name: tokens / sum(allocations.values()) for name, tokens in allocations.items()}
    sft_quota = quotas(sft_weights, SFT_PROPORTIONAL_DOCS, SFT_FLOOR_DOCS)
    shortfalls = {}
    for name, quota in sorted(sft_quota.items()):
        path = sft_paths[name]
        store = stores[path]
        assert isinstance(store, PackedStore)
        rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}/{name}".encode()).hexdigest()[:16], 16))
        length_table[f"sft/{name}"] = length_profile(store.lengths)
        eligible = np.flatnonzero((store.lengths >= MIN_TOKENS) & (store.lengths <= MAX_TOKENS))
        picked = [int(d) for d in rng.permutation(eligible) if int(d) not in used_docs[path]][:quota]
        if len(picked) < quota:
            shortfalls[name] = (len(picked), quota)
        cache = TreeCache.load(path, exemplar={"input_ids": np.zeros((0,), dtype=np.int32)})
        for doc, ids in zip(picked, cache.get_batch_sync(picked)):
            ids = np.asarray(ids["input_ids"])
            weight = COLD_BANK_ADAM_SFT_FRACTION * sft_weights[name] / len(picked)
            emit({"set": f"sft/{name}", "id": f"{name}/{doc}", "tokens": len(ids), "weight": weight}, ids)

    replay_weights = {name: record["weight"] for name, record in replay.items()}
    replay_total = sum(replay_weights.values())
    replay_quota = {k: v for k, v in quotas(replay_weights, REPLAY_DOCS, 0).items() if v}
    for name, quota in sorted(replay_quota.items()):
        path = replay_paths[name][0]
        store = stores[path]
        assert isinstance(store, FlatStore)
        ends = flat_document_ends(store)
        length_table[f"replay/{name}"] = length_profile(np.diff(ends, prepend=0))
        rng = random.Random(f"{SEED}/{name}")
        picked, tries = [], 0
        while len(picked) < quota and tries < 50 * quota:
            tries += 1
            doc = rng.randrange(len(ends))
            start, end = (int(ends[doc - 1]) if doc else 0), int(ends[doc])
            if not MIN_TOKENS <= end - start <= MAX_TOKENS or doc in picked:
                continue
            if any(s in used_windows[path] for s in range(start // CONTEXT, (end - 1) // CONTEXT + 1)):
                continue
            picked.append(doc)
        if len(picked) < quota:
            shortfalls[f"replay/{name}"] = (len(picked), quota)
        for doc, ids in zip(picked, store.cache.get_batch_sync(picked)):
            ids = np.asarray(ids["input_ids"])
            weight = (1 - COLD_BANK_ADAM_SFT_FRACTION) * replay_weights[name] / replay_total / len(picked)
            emit({"set": f"replay/{name}", "id": f"{path}/{doc}", "tokens": len(ids), "weight": weight}, ids)

    out.close()
    tokens = np.array([row["tokens"] for row in rows])
    summary = {
        "out": args.out,
        "documents": len(rows),
        "tokens": int(tokens.sum()),
        "token_quantiles": {q: int(np.quantile(tokens, q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "documents_over": {t: int((tokens > t).sum()) for t in LENGTH_THRESHOLDS},
        "tokens_over": {t: int(tokens[tokens > t].sum()) for t in LENGTH_THRESHOLDS},
        "sft_documents": sum(row["set"].startswith("sft/") for row in rows),
        "replay_documents": sum(row["set"].startswith("replay/") for row in rows),
        "sources": len({row["set"] for row in rows}),
        "shortfalls": shortfalls,
        "excluded_sft_documents": sum(map(len, used_docs.values())),
        "excluded_replay_windows": sum(map(len, used_windows.values())),
        "runs": run_stats,
        "length_thresholds": LENGTH_THRESHOLDS,
        "eligible_length_profile": {
            "sft_total": {
                k: sum(v[k] for n, v in length_table.items() if n.startswith("sft/"))
                for k in next(iter(length_table.values()))
            },
            "replay_sampled_caches_total": {
                k: sum(v[k] for n, v in length_table.items() if n.startswith("replay/"))
                for k in next(iter(length_table.values()))
            },
            "per_source": length_table,
        },
    }
    with fsspec.open(args.out.removesuffix(".jsonl") + ".summary.json", "w") as handle:
        handle.write(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
