# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw the REAP calibration prompts for Mochi from its V10.1 SFT mix.

``mix.MIX`` fixes how many conversations each category gives and the longest prompt it may use. A category's
sources share its quota equally. A long conversation is cut at the end of an assistant turn: half of them
keep their beginning, and half keep the opening turns plus a late stretch, so late tool calls are covered.
Conversations that share a 13-word run with an evaluation prompt are dropped.

The output holds one parquet row per prompt, in a fixed random order, and ``counts.json``.
"""

import argparse
import concurrent.futures
import functools
import hashlib
import json
import logging
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.store.tree_store import TreeStore
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.reap.mix import MIX, SAMPLES_PER_PROMPT, Category
from experiments.reap.server import TOKENIZER
from experiments.sft_new_mix.scan_sft_stores import _export_tensorstore_credentials, ngram_hashes

logger = logging.getLogger(__name__)

START_HEADER, END_OF_TURN, END_OF_TEXT = 128006, 128009, 128001
TRAINED_SAMPLES = 96
"""Sampled positions that predict a trained token; the rest come from the other positions."""
MIN_TOKENS = 64
OVERSAMPLE = 1.5
SEED = 1255
EXEMPLAR = {"input_ids": np.zeros(0, np.int32), "loss_weights": np.zeros(0, np.float32)}


HELD_OUT = 256
"""Prompts drawn the same way, after the calibration prompts, and never captured."""


def turn_ends(tokens: np.ndarray) -> np.ndarray:
    return np.flatnonzero(tokens == END_OF_TURN) + 1


def cut_prompt(
    tokens: np.ndarray, trained: np.ndarray, limit: int, *, late: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a conversation into ``limit`` tokens so that it ends with an assistant turn.

    ``trained[i]`` says whether token ``i + 1`` was trained, so an assistant turn is one whose end marker
    is trained. With ``late``, the opening turns up to the first assistant turn are followed by the last
    turns that fit. Returns None when no cut works.
    """
    if len(tokens) <= limit:
        return tokens, trained
    ends = turn_ends(tokens)
    if not len(ends):
        return tokens[:limit], trained[:limit]
    assistant = ends[trained[ends - 2]]
    if late and len(assistant):
        starts = np.concatenate([[0], ends[:-1]])
        opening = int(starts[ends == assistant[0]][0])
        last = int(assistant[-1])
        fits = starts[(starts > opening) & (last - starts <= limit - opening) & (starts < last)]
        if opening and len(fits):
            keep = np.r_[0:opening, int(fits[0]) : last]
            kept = trained[keep]
            kept[opening - 1] = trained[fits[0] - 1]
            return tokens[keep], kept
    fits = assistant[assistant <= limit]
    if not len(fits):
        # A single reply longer than the limit: keep its beginning.
        return (tokens[:limit], trained[:limit]) if trained[: limit - 1].any() else None
    return tokens[: fits[-1]], trained[: fits[-1]]


def sample_positions(trained: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sorted positions whose expert inputs are kept, padded with -1."""
    inside, outside = np.flatnonzero(trained), np.flatnonzero(~trained)
    outside = outside[outside > 0]
    take = min(len(inside), max(TRAINED_SAMPLES, SAMPLES_PER_PROMPT - len(outside)))
    rest = min(len(outside), SAMPLES_PER_PROMPT - take)
    chosen = np.concatenate([rng.choice(inside, take, replace=False), rng.choice(outside, rest, replace=False)])
    return np.pad(np.sort(chosen), (0, SAMPLES_PER_PROMPT - len(chosen)), constant_values=-1).astype(np.int32)


def source_quotas(catalog: dict, category: Category, prompts: int) -> dict[str, int]:
    """Split a category's prompts equally between its sources, within the rows each one has.

    A quota is shared per listed prefix first and then per source, so a family with many sources
    does not crowd out the others.
    """
    rows = {}
    groups = []
    for prefix in category.sources:
        members = sorted(name for name in catalog if name.startswith(prefix))
        if not members:
            raise ValueError(f"no source starts with {prefix}")
        rows |= {name: sum(catalog[name]["ledger"]["shard_rows"].values()) for name in members}
        groups.append(members)
    quotas = dict.fromkeys(rows, 0)
    share = [divmod(prompts, len(groups))[0] + (i < prompts % len(groups)) for i in range(len(groups))]
    spare = 0
    for members, amount in zip(groups, share, strict=True):
        for i, name in enumerate(members):
            want = amount // len(members) + (i < amount % len(members))
            quotas[name] = min(want, int(rows[name] / OVERSAMPLE))
            spare += want - quotas[name]
    for name in sorted(rows, key=rows.get, reverse=True)[:1]:
        quotas[name] += spare
    return {name: amount for name, amount in quotas.items() if amount}


def read_rows(entry: dict, name: str, wanted: int) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    """Random conversations of one source, read from at most eight of its shards."""
    rng = np.random.default_rng([SEED, int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")])
    shards = [(shard, rows) for shard, rows in sorted(entry["ledger"]["shard_rows"].items()) if rows]
    order = rng.permutation(len(shards))
    picked, held = [], 0
    for index in order:
        picked.append(shards[index])
        held += shards[index][1]
        if held >= wanted and len(picked) >= min(8, 1 + wanted // 32):
            break
    owner = np.repeat(np.arange(len(picked)), [rows for _, rows in picked])
    local = np.concatenate([np.arange(rows) for _, rows in picked])
    chosen = rng.choice(len(owner), min(wanted, len(owner)), replace=False)
    found = []
    for index, (shard, _) in enumerate(picked):
        rows = np.sort(local[chosen[owner[chosen] == index]]).tolist()
        if not rows:
            continue
        store = TreeStore.open(EXEMPLAR, prefix_join(entry["cache_dir"], shard), mode="r", cache_metadata=True)
        for start in range(0, len(rows), 32):
            batch = store.get_batch_sync(rows[start : start + 32])
            for row, value in zip(rows[start : start + 32], batch, strict=True):
                found.append((shard, row, value["input_ids"], value["loss_weights"] > 0))
    return [found[i] for i in rng.permutation(len(found))]


def draw_source(
    catalog: dict, tokenizer, blocked: np.ndarray, job: tuple[str, str, int, int, int]
) -> tuple[list[dict], Counter]:
    """Rows for one source; ``job`` is ``(category, source, calibration rows, held-out rows, max tokens)``."""
    category, source, wanted, held_out, limit = job
    rng = np.random.default_rng([SEED, wanted, limit])
    kept, seen, dropped = [], set(), Counter()
    for shard, row, tokens, trained in read_rows(catalog[source], source, int((wanted + held_out) * OVERSAMPLE) + 16):
        if len(kept) == wanted + held_out:
            break
        cut = cut_prompt(tokens, trained, limit, late=len(kept) % 2 == 1)
        if cut is None or len(cut[0]) < MIN_TOKENS or not cut[1].any():
            dropped["unusable"] += 1
            continue
        key = hashlib.sha256(cut[0].astype(np.int32).tobytes()).hexdigest()
        if key in seen:
            dropped["repeated"] += 1
            continue
        if np.isin(ngram_hashes(tokenizer.decode(cut[0].tolist())), blocked).any():
            dropped["shares text with an evaluation"] += 1
            continue
        seen.add(key)
        kept.append(
            {
                "category": category,
                "source": source,
                "shard": shard,
                "row": row,
                "source_tokens": len(tokens),
                "held_out": len(kept) >= wanted,
                "input_ids": cut[0].astype(np.int32),
                "trained": cut[1],
                "sampled": sample_positions(cut[1], rng),
            }
        )
    if len(kept) < wanted + held_out:
        dropped["missing"] = wanted + held_out - len(kept)
    logger.info("%s: kept %d, dropped %s", source, len(kept), dict(dropped))
    return kept, dropped


def build(catalog_path: str, blocked_path: str, output: str) -> dict:
    catalog = json.loads(StoragePath(catalog_path).read_bytes())["splits"]["train"]
    tokenizer = load_tokenizer(*TOKENIZER)
    with StoragePath(blocked_path).open("rb") as stream:
        blocked = np.load(stream)
    total = sum(category.prompts for category in MIX.values())
    jobs = []
    for name, category in MIX.items():
        held_out = source_quotas(catalog, category, round(HELD_OUT * category.prompts / total))
        for source, wanted in source_quotas(catalog, category, category.prompts).items():
            jobs.append((name, source, wanted, held_out.get(source, 0), category.max_tokens))
    draw = functools.partial(draw_source, catalog, tokenizer, blocked)
    rows, dropped = [], defaultdict(Counter)
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        for job, (kept, losses) in zip(jobs, pool.map(draw, jobs), strict=True):
            rows += kept
            dropped[job[0]] += losses
    rows = [rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))]
    counts = {}
    for name in MIX:
        members = [row for row in rows if row["category"] == name]
        used = [row for row in members if not row["held_out"]]
        counts[name] = {
            "prompts": len(used),
            "held_out": len(members) - len(used),
            "tokens": sum(len(row["input_ids"]) for row in used),
            "trained_share": round(float(np.mean(np.concatenate([row["trained"] for row in used]))), 3),
            "samples": sum(int((row["sampled"] >= 0).sum()) for row in used),
            "trained_samples": sum(int(row["trained"][row["sampled"][row["sampled"] >= 0]].sum()) for row in used),
            "cut": sum(len(row["input_ids"]) < row["source_tokens"] for row in used),
            "sources": len({row["source"] for row in used}),
            "dropped": dict(dropped[name]),
        }
    for held_out, file in ((False, "calibration.parquet"), (True, "held_out.parquet")):
        table = pa.Table.from_pylist([row for row in rows if row["held_out"] is held_out])
        with StoragePath(prefix_join(output, file)).open("wb") as stream:
            pq.write_table(table, stream)
    StoragePath(prefix_join(output, "counts.json")).write_text(json.dumps(counts, indent=1))
    return counts


if __name__ == "__main__":
    configure_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True, help="The V10.1 mix's cache_catalog.json.")
    parser.add_argument("--blocked", required=True, help="Sorted 13-word hashes of the evaluation prompts (.npy).")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    _export_tensorstore_credentials()
    print("CALIBRATION_COUNTS", json.dumps(build(args.catalog, args.blocked, args.output)), flush=True)
