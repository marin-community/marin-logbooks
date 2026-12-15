# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print which rows a Snowball-pilot draw reads, so two code trees can be compared row for row (marin-logbooks#125).

``--mode ladder`` builds the training mixture the way the Snowflake ladder trainer does, from the launcher's pilot
data config. ``--mode pilot`` builds it the way the Snowball pilots' trainer did, from the same catalog files, and
runs inside a checkout of the pilots' code. Both print one ``SLOTS`` line (the first rows' sources) and one ``ROW``
line per sampled row with a hash of its tokens.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import yaml
from haliax import Axis
from levanter.data.text.datasets import LmDataConfig
from levanter.schedule import BatchSchedule

CONTEXT = 262_144
BLOCK = 64_000
TOKENIZER = "s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18"
IDENTITY = "sft/source/identity-data"


def pilot_tree_config(share: str, data_dir: Path) -> LmDataConfig:
    import draccus  # noqa: PLC0415 - optional in the ladder tree's check path

    slots = json.loads((data_dir / "snowball_pilot_slots.json").read_text())[share]
    data = yaml.safe_load((data_dir / "sft-data.yaml").read_text())["data"]
    data["components"] = json.loads((data_dir / "sft-components.json").read_text())
    assert list(slots) == list(data["components"])
    data["train_weights"] = [(0, {name: count / BLOCK for name, count in slots.items()})]
    return draccus.decode(LmDataConfig, data)


def row_record(index: int, name: str, element: int, example) -> dict:
    tokens = np.asarray(example.tokens)
    weights = np.asarray(example.loss_weight)
    segments = example.attn_mask.segment_ids
    segment_ids = None if segments is None else np.asarray(segments[0] if isinstance(segments, tuple) else segments)
    return {
        "index": index,
        "source": name,
        "element": element,
        "tokens_sha1": hashlib.sha1(tokens.astype(np.int32).tobytes()).hexdigest(),
        "length": int(tokens.shape[0]),
        "loss_positions": int((weights > 0).sum()),
        "documents": None if segment_ids is None else len(np.unique(segment_ids[segment_ids >= 0])),
        "padding": None if segment_ids is None else int((segment_ids < 0).sum()),
        "head": tokens[:12].tolist(),
    }


def check(mode: str, share: str, seed: int, rows: int, sample_every: int, data_dir: Path, check_heldout: bool) -> None:
    data_key, _ = jax.random.split(jax.random.PRNGKey(seed), 2)
    pos = Axis("position", CONTEXT)
    if mode == "ladder":
        from experiments.grug_sft.snowflake_pivot import snowball_pilot_data_config  # noqa: PLC0415 - ladder tree only
        from experiments.grug_sft.special_token_train import (  # noqa: PLC0415 - ladder tree only
            build_train_dataset,
            verify_data_epochs,
        )

        config = snowball_pilot_data_config(float(share), TOKENIZER)
        mixture = build_train_dataset(config, max_seq_len=CONTEXT, batch_schedule=BatchSchedule(4), key=data_key)
        verify_data_epochs(mixture, rows, 1)
    else:
        config = pilot_tree_config(share, data_dir)
        mixture = config.train_mixture(pos, BatchSchedule(32), key=data_key)

    block = mixture._get_block(0)
    names = np.array(mixture.dataset_index)
    ids, elements = block[:rows] >> 16, block[:rows] & 0xFFFF
    head = names[ids]
    identity = [int(i) for i in np.flatnonzero(head == IDENTITY)]
    order_digest = hashlib.sha1(json.dumps([[n, int(e)] for n, e in zip(head, elements, strict=True)]).encode())
    case = {"mode": mode, "share": share, "seed": seed}
    print(
        "SLOTS "
        + json.dumps(
            case
            | {
                "jax": jax.__version__,
                "rows": rows,
                "sources": len(names),
                "replay": int(sum(n.startswith("pretrain/") for n in head)),
                "identity": [(i, int(elements[i]), i // 32) for i in identity],
                "sources_drawn": len(set(head)),
                "order_sha1": order_digest.hexdigest(),
            }
        ),
        flush=True,
    )

    sample = sorted(set(identity) | set(range(0, 8)) | set(range(0, rows, sample_every)) | {rows - 1})
    examples = asyncio.run(mixture.get_batch(sample))
    for index, example in zip(sample, examples, strict=True):
        record = row_record(index, str(head[index]), int(elements[index]), example)
        print("ROW " + json.dumps(case | record), flush=True)

    if check_heldout:
        train = mixture.datasets[IDENTITY].as_sync_dataset()
        heldout = config._validation_datasets_unwrapped(pos)[IDENTITY].as_sync_dataset()
        train_hashes = [hashlib.sha1(np.asarray(train[i].tokens).tobytes()).hexdigest() for i in range(len(train))]
        heldout_hashes = [hashlib.sha1(np.asarray(heldout[i].tokens).tobytes()).hexdigest() for i in range(len(heldout))]
        print(
            "HELDOUT "
            + json.dumps(
                case
                | {
                    "identity_train_rows": len(train_hashes),
                    "identity_heldout_rows": len(heldout_hashes),
                    "shared": len(set(train_hashes) & set(heldout_hashes)),
                    "heldout_sha1": heldout_hashes,
                }
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ladder", "pilot"), required=True)
    parser.add_argument("--cases", required=True, help="Comma-separated share:seed pairs, such as 0.2047:0,0.2047:2.")
    parser.add_argument("--rows", type=int, default=4_800)
    parser.add_argument("--sample-every", type=int, default=200)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).with_name("pilot_data"))
    parser.add_argument("--check-heldout", action="store_true", help="Compare training identity rows with held-out.")
    args = parser.parse_args()
    for case in args.cases.split(","):
        share, seed = case.split(":")
        check(args.mode, share, int(seed), args.rows, args.sample_every, args.data_dir, args.check_heldout)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
