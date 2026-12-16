# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the held-out text that repeats a Mochi pilot's training rows looks like (marin-logbooks#125).

For a few held-out sets this samples training rows of the same source from the pilot's first 32,000 rows and
reports, for 64-token windows: how the share of held-out windows found grows with the number of training rows,
how long the runs of repeated held-out tokens are, in how many of the sampled rows a repeated window occurs, and
the opening text of the longest repeated run.
"""

import argparse
import asyncio
import json

import jax
import numpy as np
from haliax import Axis
from heldout_overlap import CONTEXT, PILOT_ROWS, ngram_hashes
from levanter.schedule import BatchSchedule

from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import mochi_pilot_data_config
from experiments.grug.moe_hero_ep.train import build_train_dataset

WINDOW = 64
FETCH_ROWS = 8
ROW_COUNTS = (1, 2, 4, 8, 16, 32, 64, 120)
RUN_LENGTHS = (256, 1024, 4096, 16384)
PROBES = 2000
SETS = {
    "finance": "sft/source/nemotron_sft_v3/finance_v1/train",
    "interactive agent": "sft/source/nemotron_sft_v3/agentic_v2/interactive_agent",
    "math": "sft/source/nemotron_sft_v3/math_v3/train",
}


def found(queries: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    index = np.searchsorted(sorted_set, queries)
    index[index == len(sorted_set)] = 0
    return sorted_set[index] == queries


def covered_tokens(window_found: np.ndarray) -> np.ndarray:
    """Tokens that lie inside at least one found window."""
    return np.convolve(window_found.astype(np.int32), np.ones(WINDOW, dtype=np.int32)) > 0


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(a), int(b - a)) for a, b in zip(starts, stops, strict=True)]


async def run(args: argparse.Namespace) -> None:
    halves = np.random.default_rng(0).integers(1, 2**62, size=WINDOW, dtype=np.uint64)
    multipliers = halves * np.uint64(2) + np.uint64(1)
    data_key, _ = jax.random.split(jax.random.PRNGKey(args.seed), 2)
    config = mochi_pilot_data_config(float(args.share), 0)
    tokenizer = config.the_tokenizer
    mixture = build_train_dataset(config, max_seq_len=CONTEXT, batch_schedule=BatchSchedule(16), key=data_key)
    heldout = config._validation_datasets_unwrapped(Axis("position", CONTEXT))
    names = np.array(mixture.dataset_index)
    head = names[mixture._get_block(0)[:PILOT_ROWS] >> 16]
    rng = np.random.default_rng(1)

    for label, name in SETS.items():
        slots = [int(i) for i in np.flatnonzero(head == name)]
        sample = slots[:: max(1, len(slots) // args.train_rows)][: args.train_rows]
        row_hashes = []
        for start in range(0, len(sample), FETCH_ROWS):
            examples = await mixture.get_batch(sample[start : start + FETCH_ROWS])
            row_hashes += [np.unique(ngram_hashes(np.asarray(e.tokens), WINDOW, multipliers)) for e in examples]
        count = await heldout[name].async_len()
        rows = [np.asarray((await heldout[name].getitem_async(i)).tokens) for i in range(count)]
        hashes = [ngram_hashes(tokens, WINDOW, multipliers) for tokens in rows]
        all_hashes = np.concatenate(hashes)

        growth = {}
        for k in ROW_COUNTS:
            if k > len(row_hashes):
                break
            table = np.unique(np.concatenate(row_hashes[:k]))
            growth[k] = round(float(np.mean(found(all_hashes, table))), 4)
        table = np.unique(np.concatenate(row_hashes))

        lengths, longest = [], (0, 0, 0)
        for row, row_window_hashes in enumerate(hashes):
            mask = covered_tokens(found(row_window_hashes, table))
            for start, length in runs(mask):
                lengths.append(length)
                if length > longest[2]:
                    longest = (row, start, length)
        lengths = np.array(lengths)
        total_tokens = sum(len(tokens) for tokens in rows)
        repeated = int(lengths.sum())

        hit = all_hashes[found(all_hashes, table)]
        probes = rng.choice(hit, size=min(PROBES, len(hit)), replace=False)
        rows_with = np.sum([found(probes, per_row) for per_row in row_hashes], axis=0)

        row, start, length = longest
        opening = tokenizer.decode(rows[row][start : start + 96].tolist())
        print(
            "REPEAT "
            + json.dumps(
                {
                    "set": label,
                    "train_rows_in_pilot": len(slots),
                    "train_rows_used": len(sample),
                    "heldout_rows": count,
                    "share_of_windows_found_by_rows": growth,
                    "share_of_tokens_repeated": round(repeated / total_tokens, 4),
                    "runs": len(lengths),
                    "median_run_tokens": int(np.median(lengths)) if len(lengths) else 0,
                    "longest_run_tokens": int(length),
                    "share_of_repeated_tokens_in_runs_of_at_least": {
                        str(n): round(float(lengths[lengths >= n].sum() / max(repeated, 1)), 4) for n in RUN_LENGTHS
                    },
                    "rows_holding_a_repeated_window": {
                        "median": float(np.median(rows_with)),
                        "quartiles": [float(np.percentile(rows_with, q)) for q in (25, 75)],
                        "share_in_one_row": round(float(np.mean(rows_with == 1)), 4),
                        "share_in_at_least_half_the_rows": round(float(np.mean(rows_with >= len(row_hashes) / 2)), 4),
                    },
                    "longest_run_opening": opening[:400],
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
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
