"""Check number corruption on decoded Snowflake SFT examples: only digit tokens change, at about the target rate."""

import asyncio
import dataclasses
import json
import re
import sys

import haliax as hax
import jax
import numpy as np
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.number_corruption import NumberCorruptionConfig

from experiments.grug_sft.ladder import OVERTRAINED_RUNGS, STORE_MANIFEST, sft_data, stage_plans

probability = float(sys.argv[1])
plan = dataclasses.replace(stage_plans(OVERTRAINED_RUNGS[512])[-1], steps=321)
full = sft_data(plan, STORE_MANIFEST)
name = max((n for n in full.components if n.startswith("sft")), key=lambda n: full.train_weights[n])
base = LmDataConfig(
    tokenizer=full.tokenizer,
    components={name: full.components[name]},
    train_weights={name: 1.0},
    auto_build_caches=False,
    shuffle=False,
    mixture_block_size=1,
)
corrupt = dataclasses.replace(base, number_corruption=NumberCorruptionConfig(probability=probability, components=(name,)))
Pos = hax.Axis("position", plan.context)
key = jax.random.PRNGKey(0)
tok = base.the_tokenizer
plain_ds = base.train_sets(Pos, key=key)[name]
bad_ds = corrupt.train_sets(Pos, key=key)[name]
digit = re.compile(r"^\d{1,3}$")
digit_tokens = nondigit_changes = numbers = numbers_changed = 0
for i in range(3):
    a = np.asarray(asyncio.run(plain_ds.get_batch([i]))[0].tokens)
    b = np.asarray(asyncio.run(bad_ds.get_batch([i]))[0].tokens)
    is_digit = np.array([bool(digit.match(tok.decode([int(t)]))) for t in a])
    diff = a != b
    nondigit_changes += int((diff & ~is_digit).sum())
    digit_tokens += int(is_digit.sum())
    starts = np.flatnonzero(is_digit & ~np.concatenate([[False], is_digit[:-1]]))
    for s in starts:
        e = s
        while e < len(a) and is_digit[e]:
            e += 1
        numbers += 1
        numbers_changed += int(diff[s:e].any())
    if i == 0:
        for j in np.flatnonzero(diff)[:5]:
            lo, hi = max(0, j - 12), j + 12
            print("BEFORE:", repr(tok.decode([int(t) for t in a[lo:hi]])))
            print("AFTER: ", repr(tok.decode([int(t) for t in b[lo:hi]])))
print(
    json.dumps(
        {
            "component": name,
            "probability": probability,
            "numbers": numbers,
            "numbers_changed_share": numbers_changed / max(numbers, 1),
            "digit_tokens": digit_tokens,
            "nondigit_tokens_changed": nondigit_changes,
        }
    )
)
