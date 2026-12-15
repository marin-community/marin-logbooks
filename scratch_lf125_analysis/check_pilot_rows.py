# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print which rows a Mochi-pilot draw reads, so two code trees can be compared row for row (marin-logbooks#125).

``--mode mochiko`` builds the training mixture the way the Mochiko ladder trainer does, from the launcher's pilot
data config. ``--mode pilot-json`` decodes a pilot's own logged data config and builds the mixture the way the
pilots' trainer did; it runs inside a checkout of the pilots' code. Both print one ``SLOTS`` line (the first rows'
sources) and one ``ROW`` line per sampled row with a hash of its tokens.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import draccus
import jax
import numpy as np
from haliax import Axis
from levanter.data.text.datasets import LmDataConfig
from levanter.schedule import BatchSchedule

CONTEXT = 262_144
IDENTITY = "sft/source/identity-data"


def row_record(index: int, name: str, element: int, example) -> dict:
    tokens = np.asarray(example.tokens)
    weights = np.asarray(example.loss_weight)
    return {
        "index": index,
        "source": name,
        "element": element,
        "tokens_sha1": hashlib.sha1(tokens.astype(np.int32).tobytes()).hexdigest(),
        "loss_positions": int((weights > 0).sum()),
        "head": tokens[:8].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mochiko", "pilot-json"), required=True)
    parser.add_argument("--share", default="0.2047")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=32_000)
    parser.add_argument("--sample-every", type=int, default=800)
    parser.add_argument(
        "--data-json", type=Path, default=Path(__file__).with_name("pilot_data") / "mochi_pilot_data.json"
    )
    args = parser.parse_args()

    data_key, _ = jax.random.split(jax.random.PRNGKey(args.seed), 2)
    if args.mode == "mochiko":
        from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import (  # noqa: PLC0415 - Mochiko tree only
            mochi_pilot_data_config,
        )
        from experiments.grug.moe_hero_ep.train import build_train_dataset  # noqa: PLC0415 - Mochiko tree only

        config = mochi_pilot_data_config(float(args.share), 0)
        mixture = build_train_dataset(config, max_seq_len=CONTEXT, batch_schedule=BatchSchedule(16), key=data_key)
    else:
        config = draccus.decode(LmDataConfig, json.loads(args.data_json.read_text()))
        mixture = config.train_mixture(Axis("position", CONTEXT), BatchSchedule(32), key=data_key)

    block = mixture._get_block(0)
    names = np.array(mixture.dataset_index)
    ids, elements = block[: args.rows] >> 16, block[: args.rows] & 0xFFFF
    head = names[ids]
    identity = [int(i) for i in np.flatnonzero(head == IDENTITY)]
    order_digest = hashlib.sha1(json.dumps([[n, int(e)] for n, e in zip(head, elements, strict=True)]).encode())
    case = {"mode": args.mode, "share": args.share, "seed": args.seed}
    print(
        "SLOTS "
        + json.dumps(
            case
            | {
                "rows": args.rows,
                "sources": len(names),
                "replay": int(sum(n.startswith("pretrain/") for n in head)),
                "identity": [(i, int(elements[i]), i // 32) for i in identity],
                "sources_drawn": len(set(head)),
                "order_sha1": order_digest.hexdigest(),
            }
        ),
        flush=True,
    )
    replay = [int(i) for i in np.flatnonzero(np.char.startswith(head, "pretrain/"))][:12]
    sample = sorted(
        set(identity) | set(replay) | set(range(0, 8)) | set(range(0, args.rows, args.sample_every)) | {args.rows - 1}
    )
    examples = asyncio.run(mixture.get_batch(sample))
    for index, example in zip(sample, examples, strict=True):
        print("ROW " + json.dumps(case | row_record(index, str(head[index]), int(elements[index]), example)), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
