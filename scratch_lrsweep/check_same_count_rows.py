# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count the identity-data rows a same-count Snowflake control run draws (marin-logbooks#125).

The same-count pilots apportion 4,800 rows over the grouped 10.05 SFT mix. identity-data falls below one row per
half block there, so it is pooled with the other small sources and its rows are drawn by chance. For each replay
share this script rebuilds the run's training mixture, hashes the rows drawn from the pooled component, and compares
them with every identity-data row and with the identity-data rows held out for scoring.
"""

import argparse
import asyncio
import dataclasses
import hashlib
import json

import jax
import numpy as np
from haliax import Axis
from levanter.data.text.datasets import LmDataConfig
from levanter.schedule import BatchSchedule

from experiments.grug_sft import snowflake_pivot as sp
from experiments.grug_sft.special_token_lr import SFT_POOLED_COMPONENT
from experiments.grug_sft.special_token_train import build_train_dataset

CONTEXT = 262_144
STEPS = 1_200
ROWS_PER_UPDATE = 4
IDENTITY = "identity-data"
IDENTITY_COMPONENT = "sft/source/identity-data"


def token_hash(example) -> str:
    return hashlib.sha1(np.asarray(example.tokens).astype(np.int32).tobytes()).hexdigest()


def control_data_config(inputs, plan, share: float) -> LmDataConfig:
    return sp.data_config(sp.Arm.CONTROL, inputs, plan, "rowcheck", sp.PIVOT_URL, 1.0 - share)


def identity_child_hashes(config: LmDataConfig, data_key) -> list[str]:
    """Hashes of every identity-data row as the pooled component packs it."""
    pooled = config.components[SFT_POOLED_COMPONENT]
    child = pooled.children[IDENTITY]
    alone = dataclasses.replace(config, components={"only": child}, train_weights={"only": 1.0}, shuffle=False)
    mixture = build_train_dataset(alone, max_seq_len=CONTEXT, batch_schedule=BatchSchedule(4), key=data_key)
    rows = mixture.datasets["only"].as_sync_dataset()
    return [token_hash(rows[i]) for i in range(len(rows))]


def heldout_identity_hashes(tokenizer: str) -> list[str]:
    """Hashes of the identity-data rows the Snowball pilots hold out, which are the rows the scorer reads."""
    pilot = sp.snowball_pilot_data_config(0.2047, tokenizer)
    heldout = pilot._validation_datasets_unwrapped(Axis("position", CONTEXT))[IDENTITY_COMPONENT].as_sync_dataset()
    return [token_hash(heldout[i]) for i in range(len(heldout))]


def check(share: float, seed: int, inputs, plan, heldout: set[str]) -> None:
    data_key, _ = jax.random.split(jax.random.PRNGKey(seed), 2)
    config = control_data_config(inputs, plan, share)
    pooled_children = list(config.components[SFT_POOLED_COMPONENT].children)
    case = {"share": share, "seed": seed}
    if IDENTITY not in pooled_children:
        standalone = IDENTITY_COMPONENT in config.components
        print("CASE " + json.dumps(case | {"identity_pooled": False, "identity_standalone": standalone}), flush=True)
        return
    identity = set(identity_child_hashes(config, data_key))
    mixture = build_train_dataset(config, max_seq_len=CONTEXT, batch_schedule=BatchSchedule(4), key=data_key)
    block = mixture._get_block(0)
    names = np.array(mixture.dataset_index)
    rows = STEPS * ROWS_PER_UPDATE
    head = names[block[:rows] >> 16]
    pooled_rows = [int(i) for i in np.flatnonzero(head == SFT_POOLED_COMPONENT)]
    examples = asyncio.run(mixture.get_batch(pooled_rows))
    hashes = [token_hash(example) for example in examples]
    drawn = [(row, row // ROWS_PER_UPDATE) for row, h in zip(pooled_rows, hashes, strict=True) if h in identity]
    leaked = [row for row, h in zip(pooled_rows, hashes, strict=True) if h in heldout]
    print(
        "CASE "
        + json.dumps(
            case
            | {
                "identity_pooled": True,
                "block_rows": len(block),
                "components": len(names),
                "pooled_children": len(pooled_children),
                "pooled_rows_drawn": len(pooled_rows),
                "identity_rows_in_store": len(identity),
                "identity_rows_drawn": len(drawn),
                "identity_rows_at": drawn,
                "heldout_identity_rows_drawn": leaked,
                "replay_rows": int(sum(name.startswith("pretrain/") for name in head)),
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shares", default="0.2047,0.05,0.1,0.4,0.6,0", help="Comma-separated replay shares.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=512)
    args = parser.parse_args()

    inputs = sp.PLATFORM_INPUTS[sp.Platform.GPU]
    sp.special_token_lr.TOKENIZER = inputs.tokenizer
    rung = dataclasses.replace(sp.OVERTRAINED_RUNGS[args.width], namespace=sp.NAMESPACE)
    sft = next(plan for plan in sp.stage_plans(rung) if plan.stage == sp.Stage.SFT)
    plan = dataclasses.replace(sft, start_step=0, steps=STEPS)
    assert plan.batch == ROWS_PER_UPDATE and plan.context == CONTEXT, (plan.batch, plan.context)

    heldout = set(heldout_identity_hashes(inputs.tokenizer))
    print("HELDOUT " + json.dumps({"identity_heldout_rows": len(heldout)}), flush=True)
    for share in args.shares.split(","):
        check(float(share), args.seed, inputs, plan, heldout)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
