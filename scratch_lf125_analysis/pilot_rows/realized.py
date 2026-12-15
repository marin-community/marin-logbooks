"""Reproduce the Snowball pilots' realized draws with the ladder checkout's own MixtureDataset.

Uses placeholder datasets: the slot order depends only on the key, the component order, the weights and the block size.
"""
import json, sys
import jax
import numpy as np
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset

REPO = "/home/exedev/src/lf125-sf/experiments/post_training/snowball_sft_data/"
CFG = "/home/exedev/Documents/lf125/sbcfg/cfg/"
order = list(json.load(open(REPO + "sft-components.json")))
RUNS = {
    "20.47% seed0": ("c150-base-control-fp32-mochi-20261119", 0),
    "10% seed0": ("c150-base-replay10-6164muonh-fp32-20261120", 0),
    "40% seed0": ("c150-base-replay40-6164muonh-fp32-20261120", 0),
    "60% seed0": ("c150-base-replay60-6164muonh-fp32-20261120", 0),
    "5% seed0": ("c150-base-replay05-6164muonh-fp32-20261120", 0),
    "0% seed0": ("c150-base-bankadam-fp32-armE-r0-1h-u150-20261123-rno2a", 0),
    "20.47% seed2": ("c150-base-control-seed2-6164muonh-fp32-20261121-rno2a", 2),
}
print("jax", jax.__version__, "threefry_partitionable", jax.config.jax_threefry_partitionable)
for label, (run, seed) in RUNS.items():
    weights_any = json.load(open(CFG + run + ".json"))["data"]["train_weights"][0][1]
    weights = {name: weights_any[name] for name in order}  # config order
    datasets = {name: ListAsyncDataset([0]) for name in order}
    data_key, _ = jax.random.split(jax.random.PRNGKey(seed), 2)
    mix_key, _ = jax.random.split(data_key)
    mix = MixtureDataset(datasets, weights, 64_000, key=mix_key)
    block = mix._get_block(0)
    ids, elems = block >> 16, block & 0xFFFF
    names = np.array(mix.dataset_index)
    counts = np.bincount(ids, minlength=len(names))
    expect = np.rint(np.array([weights[n] for n in names]) * 64_000).astype(int)
    assert (counts == expect).all()
    out = [label]
    for n in (4_800, 16_000):
        head = names[ids[:n]]
        replay = sum(h.startswith("pretrain/") for h in head)
        ident = [(int(i), int(elems[i]), i // 32) for i in range(n) if head[i] == "sft/source/identity-data"]
        zero = len({x for x in names if not x.startswith("pretrain/")} - set(head))
        out.append(f"N={n}: replay {replay}, identity {len(ident)} (slot, element, update) {ident}, SFT sources with 0 draws {zero}")
    print(" | ".join(out), flush=True)
