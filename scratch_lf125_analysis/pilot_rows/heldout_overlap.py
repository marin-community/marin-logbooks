# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Share of each held-out SFT set's token n-grams that also occur in the rows a Mochi pilot trained on (#125).

Rebuilds the training mixture of Mochi's from-base pilots and samples each source's rows among the pilot's first
32,000. For each held-out set it hashes every n-gram of the held-out sequences and prints the share that also
occurs in the sampled training rows of the same source, the largest share for any other source, and the share that
repeats inside the held-out set. Long spans shared with the training rows can be learned by memorizing them.
"""

import argparse
import asyncio
import json

import jax
import numpy as np
from haliax import Axis
from levanter.schedule import BatchSchedule

from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import mochi_pilot_data_config
from experiments.grug.moe_hero_ep.train import build_train_dataset

CONTEXT = 262_144
PILOT_ROWS = 32_000
FETCH_ROWS = 8
REPLAY = "replay"


def ngram_hashes(tokens: np.ndarray, n: int, multipliers: np.ndarray) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(tokens.astype(np.uint64), n)
    return windows @ multipliers[:n]


def share_in(queries: np.ndarray, sorted_set: np.ndarray) -> float:
    index = np.searchsorted(sorted_set, queries)
    index[index == len(sorted_set)] = 0
    return float(np.mean(sorted_set[index] == queries))


async def train_hashes(mixture, slots: list[int], sizes: tuple[int, ...], multipliers: np.ndarray) -> dict:
    parts = {n: [] for n in sizes}
    for start in range(0, len(slots), FETCH_ROWS):
        examples = await mixture.get_batch(slots[start : start + FETCH_ROWS])
        for n in sizes:
            chunk = np.concatenate([ngram_hashes(np.asarray(e.tokens), n, multipliers) for e in examples])
            parts[n].append(np.unique(chunk))
    return {n: np.unique(np.concatenate(parts[n])) for n in sizes}


async def heldout_tokens(dataset) -> list[np.ndarray]:
    count = await dataset.async_len()
    return [np.asarray((await dataset.getitem_async(i)).tokens) for i in range(count)]


async def run(args: argparse.Namespace) -> None:
    sizes = tuple(int(n) for n in args.ngrams.split(","))
    halves = np.random.default_rng(0).integers(1, 2**62, size=max(sizes), dtype=np.uint64)
    multipliers = halves * np.uint64(2) + np.uint64(1)
    data_key, _ = jax.random.split(jax.random.PRNGKey(args.seed), 2)
    config = mochi_pilot_data_config(float(args.share), 0)
    mixture = build_train_dataset(config, max_seq_len=CONTEXT, batch_schedule=BatchSchedule(16), key=data_key)
    heldout = config._validation_datasets_unwrapped(Axis("position", CONTEXT))
    names = np.array(mixture.dataset_index)
    head = names[mixture._get_block(0)[:PILOT_ROWS] >> 16]
    sets = sorted(name for name in heldout if name.startswith("sft/"))
    print("START " + json.dumps({"heldout_sets": sets, "ngrams": sizes, "train_rows_cap": args.train_rows}), flush=True)

    slots_by_source = {name: [int(i) for i in np.flatnonzero(head == name)] for name in sets}
    slots_by_source[REPLAY] = [int(i) for i in np.flatnonzero(np.char.startswith(head, "pretrain/"))]
    trained, rows_used = {}, {}
    for name, slots in slots_by_source.items():
        stride = max(1, len(slots) // args.train_rows)
        sample = slots[::stride][: args.train_rows]
        rows_used[name] = len(sample)
        trained[name] = await train_hashes(mixture, sample, sizes, multipliers) if sample else None
        print("TRAIN " + json.dumps({"source": name, "rows_in_pilot": len(slots), "rows_used": len(sample)}), flush=True)

    for name in sets:
        rows = await heldout_tokens(heldout[name])
        for n in sizes:
            hashes = np.concatenate([ngram_hashes(tokens, n, multipliers) for tokens in rows])
            by_source = {
                source: round(share_in(hashes, table[n]), 4) for source, table in trained.items() if table is not None
            }
            others = {source: share for source, share in by_source.items() if source != name}
            top_other = max(others, key=others.get)
            print(
                "CASE "
                + json.dumps(
                    {
                        "heldout": name,
                        "n": n,
                        "heldout_rows": len(rows),
                        "train_rows_in_pilot": len(slots_by_source[name]),
                        "train_rows_used": rows_used[name],
                        "same_source": by_source.get(name),
                        "top_other_source": top_other,
                        "top_other_share": others[top_other],
                        "replay": by_source.get(REPLAY),
                        "repeats_inside_heldout": round(1.0 - len(np.unique(hashes)) / len(hashes), 4),
                    }
                ),
                flush=True,
            )
    print("DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", default="0.2047", help="Replay share of the pilot.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-rows", type=int, default=120, help="Training rows sampled per source.")
    parser.add_argument("--ngrams", default="16,64")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
