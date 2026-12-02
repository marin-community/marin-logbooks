"""Relative parameter change between Snowflake checkpoints (start vs arms, and arm vs arm).

Usage: python -m scratch_sfc.param_diff <width> <start ckpt> <arm ckpt> [<arm ckpt> ...]
"""

import json
import sys

import jax
import jax.numpy as jnp
from haliax.partitioning import set_mesh
from levanter.grug.sharding import compact_grug_mesh

from scratch_sfc.export_hf import load_params, snowball_config


def flat(params) -> dict[str, jax.Array]:
    leaves = jax.tree_util.tree_leaves_with_path(params)
    return {jax.tree_util.keystr(p): x for p, x in leaves if hasattr(x, "shape") and x.size > 1}


def rel(a: dict, b: dict) -> float:
    num = sum(float(jnp.sum((a[k].astype(jnp.float32) - b[k].astype(jnp.float32)) ** 2)) for k in a)
    den = sum(float(jnp.sum(a[k].astype(jnp.float32) ** 2)) for k in a)
    return (num / den) ** 0.5


def main() -> None:
    width, start, arms = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    config = snowball_config(width)
    mesh = compact_grug_mesh()
    with set_mesh(mesh):
        base = flat(load_params(config, start, mesh))
        loaded = {a: flat(load_params(config, a, mesh)) for a in arms}
    out = {"vs_start": {a: rel(p, base) for a, p in loaded.items()}}
    names = list(loaded)
    out["pairwise"] = {f"{x} | {y}": rel(loaded[x], loaded[y]) for i, x in enumerate(names) for y in names[i + 1 :]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
