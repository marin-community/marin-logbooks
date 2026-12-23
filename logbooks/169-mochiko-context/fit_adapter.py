# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train and store a small query intervention on the frozen native scorer."""

import argparse
import hashlib
import io
import json
import math
from typing import Literal

import jax
import numpy as np
import optax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from rigging.filesystem.buckets import filesystem_for

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling

from .native import NativeScorer
from .query_adapter import HeadScale, QueryParams, Rank8, init_adapter, train_step

EARLY = LogScaling(n_floor=5_632, alpha=0.113, power=1.0)
QK = 1.48


def pack_adapter(params: QueryParams, checkpoint: str, *, provenance: dict) -> bytes:
    """Bind the FP32 arrays to their source weights and training record."""
    meta = dict(checkpoint=checkpoint, provenance=provenance)
    with io.BytesIO() as data:
        np.savez(data, metadata=json.dumps(meta, allow_nan=False), **params._asdict())
        return data.getvalue()


def unpack_adapter(blob: bytes, checkpoint: str, mesh: jax.sharding.Mesh) -> QueryParams:
    """Check checkpoint identity and place the intervention on the native mesh."""
    sharding = NamedSharding(mesh, P())
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["checkpoint"] != checkpoint:
            raise ValueError("Query intervention was fitted on different weights")
        arrays = {field: data[field] for field in data.files if field != "metadata"}
        if any(value.dtype != np.float32 or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("Expected finite FP32 adapter tensors")
        if set(arrays) == {"down", "up"}:
            return Rank8(jax.device_put(arrays["down"], sharding), jax.device_put(arrays["up"], sharding))
        if set(arrays) == {"log_scale"}:
            return HeadScale(jax.device_put(arrays["log_scale"], sharding))
        raise ValueError("Unknown adapter fields")


def load_adapter(path: str, checkpoint: str, mesh: jax.sharding.Mesh) -> tuple[QueryParams, str]:
    fs, key = filesystem_for(path)
    data = fs.cat_file(key)
    return unpack_adapter(data, checkpoint, mesh), hashlib.sha256(data).hexdigest()


def read_rows(path: str, digest: str) -> tuple[np.ndarray, np.ndarray]:
    fs, key = filesystem_for(path)
    blob = fs.cat_file(key)
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Training rows changed")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        return data["tokens"], data["weights"]


def fit(
    scorer: NativeScorer,
    tokens: np.ndarray,
    weights: np.ndarray,
    *,
    kind: Literal["rank8", "scale"],
    rate: float,
    seed: int,
    save: list[int],
):
    """Yield each requested prefix of a single pass through the fixed training rows."""
    model = scorer.model
    batch = scorer.mesh.size
    if tokens.shape != weights.shape or tokens.ndim != 2 or len(tokens) < save[-1] * batch:
        raise ValueError("Expected enough intact training rows and predictor weights")
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))
    with jax.set_mesh(scorer.mesh):
        params = init_adapter(model.config, kind=kind, seed=seed)
        state = opt.init(params)
        segments = jax.device_put(np.zeros((batch, tokens.shape[1]), np.int32), scorer.sharding)
        for step in range(1, save[-1] + 1):
            index = slice((step - 1) * batch, step * batch)
            ids = jax.device_put(tokens[index], scorer.sharding)
            weight = jax.device_put(weights[index], scorer.sharding)
            params, state, metrics = train_step(model, params, state, opt, ids, segments, weight)
            scalars = {k: float(v) for k, v in metrics.items()}
            if not all(map(math.isfinite, scalars.values())) or scalars["weight"] <= 0:
                raise ValueError(f"Unexpected training result at step {step}, {scalars}")
            if step <= 3 or step in save or step % 32 == 0:
                print(json.dumps(dict(step=step, **scalars)), flush=True)
            if step in save:
                yield step, params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--kind", choices=["rank8", "scale"], required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--save", nargs="+", type=int, required=True)
    args = parser.parse_args()
    if args.save != sorted(set(args.save)) or args.save[0] < 1:
        parser.error("--save needs increasing positive steps")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("Use a positive finite rate")
    fs, key = filesystem_for(args.out)
    for step in args.save:
        if fs.exists(f"{key}-{step}.npz"):
            raise FileExistsError(f"{args.out}-{step}.npz")
    scorer = NativeScorer(args.size, "ctx65k", args.checkpoint, qk_mult=QK, log_scale=EARLY)
    tokens, weights = read_rows(args.rows, args.sha256)
    print("loaded", args.checkpoint, tokens.shape, flush=True)
    written = {}
    for step, params in fit(scorer, tokens, weights, kind=args.kind, rate=args.rate, seed=args.seed, save=args.save):
        meta = dict(steps=step, rows_sha256=args.sha256, rate=args.rate, seed=args.seed, batch=scorer.mesh.size)
        blob = pack_adapter(params, scorer.checkpoint, provenance=meta)
        unpack_adapter(blob, scorer.checkpoint, scorer.mesh)
        fs.pipe_file(f"{key}-{step}.npz", blob)
        written[f"{args.out}-{step}.npz"] = hashlib.sha256(blob).hexdigest()
    print(json.dumps(dict(steps=args.save[-1], adapter_sha256=written)), flush=True)


if __name__ == "__main__":
    main()
