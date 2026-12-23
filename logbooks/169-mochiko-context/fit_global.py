# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit and score frozen-model global attention residuals on 65K trials.

Train with --size d768 --checkpoint DIRECT128 --rows ARCHIVE --rate .003
--save 0 32 128 512 --out PREFIX. For an initial one-step parity check use
--smoke --save 0 1 with a separate prefix. Each save writes PREFIX-STEP.npz.

Score with the usual measure options, --stage ctx65k --checkpoint DIRECT128
and --adapter PREFIX-128.npz. Omit --adapter for the frozen parent or another
ordinary checkpoint. All runs use growing attention at 1.48 / 16384 / .20 / 1.
"""

import argparse
import hashlib
import io
import json
import math
import sys
import time

import jax
import numpy as np
import optax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer

from . import measure
from .fit_adapter import read_rows
from .global_adapter import adapted_model, gain_shape, init_gains, train_step
from .interpolate import Endpoint
from .native import TOKENIZER_REVISION, NativeScorer, target_logprobs
from .query_adapter import RAMP_FLOOR

QK = 1.48
GROWING = LogScaling(n_floor=RAMP_FLOOR, alpha=0.2, power=1.0)
ROWS_SHA256 = "b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502"
ROW_COUNT = 512
WIDTH = 65_536


def model_identity(endpoint: Endpoint, size: str, cfg: GrugModelConfig) -> dict:
    """Record the permanent checkpoint, authoritative weight source and loaded attention settings."""
    attention = LogScaling(cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.log_scaling_power)
    if cfg.qk_mult != QK or attention != GROWING:
        raise ValueError("Expected the fixed 65K growing attention settings")
    return dict(
        checkpoint=endpoint.path,
        checkpoint_metadata_sha256=endpoint.metadata_digest,
        checkpoint_weights=endpoint.weights,
        expert_placement=endpoint.placement,
        size=size,
        stage="ctx65k",
        tokenizer_revision=TOKENIZER_REVISION,
        qk=cfg.qk_mult,
        log_scaling_n_floor=cfg.log_scaling_n_floor,
        log_scaling_alpha=cfg.log_scaling_alpha,
        log_scaling_power=cfg.log_scaling_power,
        depth=cfg.num_layers,
        global_every=cfg.global_every,
        gain_shape=list(gain_shape(cfg)),
    )


def _load(size: str, checkpoint: str) -> tuple[NativeScorer, dict]:
    endpoint = Endpoint.open(checkpoint.rstrip("/"))
    scorer = NativeScorer(size, "ctx65k", endpoint.path, qk_mult=QK, log_scale=GROWING)
    loaded = Endpoint.open(scorer.checkpoint)
    if loaded != endpoint:
        raise ValueError("Checkpoint identity changed during restore")
    return scorer, model_identity(loaded, size, scorer.model.config)


def _recipe(step: int, rate: float) -> dict:
    if not 0 <= step <= ROW_COUNT or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid global adapter training step or rate")
    return dict(
        kind="global_output_diagonal_v1",
        floor=RAMP_FLOOR,
        ramp="clip(log4(visible/floor),0,1)",
        rows_sha256=ROWS_SHA256,
        sequence_length=WIDTH,
        batch=1,
        optimizer="adam",
        clip_norm=1.0,
        rate=rate,
        step=step,
    )


def pack_adapter(gains: jax.Array, model: dict, *, step: int, rate: float) -> bytes:
    """Store only the small FP32 intervention, its binding and training provenance."""
    params = np.asarray(gains)
    recipe = _recipe(step, rate)
    metadata = dict(model=model, recipe=recipe, gains_sha256=hashlib.sha256(params).hexdigest())
    with io.BytesIO() as buffer:
        np.savez(buffer, gains=params, metadata=json.dumps(metadata, allow_nan=False))
        return buffer.getvalue()


def unpack_adapter(blob: bytes, model: dict, mesh: jax.sharding.Mesh) -> tuple[jax.Array, dict]:
    """Validate an adapter against the loaded native checkpoint and the pinned training rows."""
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        gains = archive["gains"]
    recipe = metadata["recipe"]
    if metadata["model"] != model or recipe != _recipe(recipe["step"], recipe["rate"]):
        raise ValueError("Global adapter binding or training recipe mismatch")
    if (
        list(gains.shape) != model["gain_shape"]
        or gains.dtype != np.float32
        or not np.isfinite(gains).all()
        or hashlib.sha256(gains).hexdigest() != metadata["gains_sha256"]
        or (recipe["step"] == 0 and gains.any())
    ):
        raise ValueError("Invalid global gains")
    return jax.device_put(gains, NamedSharding(mesh, P())), recipe


def smoke(model: Transformer, learned: jax.Array, tokens: jax.Array, *, floor: int = RAMP_FLOOR) -> dict:
    """Check the first intact row with the native target scorer at initialization and after one update."""
    positions = np.r_[0, floor // 2, floor - 1, np.linspace(floor, tokens.shape[1] - 2, 32, dtype=np.int32)]
    indices = np.tile(positions.astype(np.int32), (tokens.shape[0], 1))
    labels = np.take_along_axis(np.asarray(tokens), indices + 1, axis=1)
    idx, targets = (jax.device_put(x, tokens.sharding) for x in (indices, labels))

    def evaluate(weights):
        return np.asarray(target_logprobs(weights, tokens, idx, targets))

    native = evaluate(model)
    zero = evaluate(adapted_model(model, init_gains(model.config), floor=floor))
    tuned = evaluate(adapted_model(model, learned, floor=floor))
    if not np.isfinite(tuned).all() or not np.array_equal(native, zero):
        raise ValueError("Invalid scores or zero adapter differs from native predictions")
    protected = positions < floor
    if not np.array_equal(native[:, protected], tuned[:, protected]):
        raise ValueError("A protected predictor changed after the update")
    return dict(
        native_equal=True,
        protected_equal=True,
        long_changed=int(np.count_nonzero(native[:, ~protected] != tuned[:, ~protected])),
        max_logp_change=float(np.max(np.abs(native - tuned))),
    )


def fit(
    scorer: NativeScorer,
    tokens: np.ndarray,
    weights: np.ndarray,
    *,
    rate: float,
    save: list[int],
    check_first: bool,
):
    """Take one Adam step per intact row in archive order, keeping native weights fixed."""
    if scorer.mesh.size != 1 or tokens.shape != (ROW_COUNT, WIDTH) or tokens.shape != weights.shape:
        raise ValueError("Use a single device and the 512 intact 65K training rows")
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))
    with jax.set_mesh(scorer.mesh):
        gains = init_gains(scorer.model.config)
        state = opt.init(gains)
        segments = jax.device_put(np.zeros((1, WIDTH), np.int32), scorer.sharding)
        if 0 in save:
            yield 0, gains
        for step in range(1, save[-1] + 1):
            ids, weight = (jax.device_put(x[step - 1 : step], scorer.sharding) for x in (tokens, weights))
            start = time.perf_counter()
            gains, state, metrics = train_step(scorer.model, gains, state, opt, ids, segments, weight)
            values = {k: float(v) for k, v in metrics.items()}
            host = np.asarray(gains)
            if not np.isfinite(host).all() or not all(map(math.isfinite, values.values())) or values["weight"] <= 0:
                raise ValueError(f"Invalid adapter state at step {step} with metrics {values}")
            if step <= 3 or step % 32 == 0 or step in save:
                rms = np.sqrt(np.mean(host**2, axis=1)).tolist()
                print(json.dumps(dict(step=step, **values, rms=rms, seconds=time.perf_counter() - start)), flush=True)
            if step == 1 and check_first:
                if not np.all(np.any(host != 0, axis=1)):
                    raise ValueError("A global layer received no update")
                print(json.dumps(smoke(scorer.model, gains, ids)), flush=True)
            if step in save:
                yield step, gains


def _train(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, choices=("d768", "d1024"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--rate", required=True, type=float)
    parser.add_argument("--save", required=True, type=int, nargs="+")
    parser.add_argument("--out", required=True, help="Output prefix for per-step .npz files.")
    parser.add_argument("--smoke", action="store_true", help="Check native parity on the first training row.")
    args = parser.parse_args(argv)
    if args.save != sorted(set(args.save)) or args.save[0] < 0 or (args.smoke and args.save[-1] < 1):
        parser.error("Use increasing nonnegative steps and at least one update for --smoke")
    _recipe(args.save[-1], args.rate)
    configure_coreweave_s3()
    fs, key = filesystem_for(args.out)
    for step in args.save:
        if fs.exists(f"{key}-{step}.npz"):
            raise FileExistsError(f"{args.out}-{step}.npz")
    tokens, weights = read_rows(args.rows, ROWS_SHA256)
    scorer, model = _load(args.size, args.checkpoint)
    print(json.dumps(dict(model=model, rows_sha256=ROWS_SHA256)), flush=True)
    for step, gains in fit(scorer, tokens, weights, rate=args.rate, save=args.save, check_first=args.smoke):
        blob = pack_adapter(gains, model, step=step, rate=args.rate)
        unpack_adapter(blob, model, scorer.mesh)
        fs.pipe_file(f"{key}-{step}.npz", blob)
        print(json.dumps(dict(saved=step, adapter_sha256=hashlib.sha256(blob).hexdigest())), flush=True)


def _score(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="Omit for an ordinary native checkpoint under the same attention settings.")
    parser.add_argument("--adapter-sha256", help="Optional expected digest of the saved .npz archive.")
    args = measure.parse_args(argv, parser=parser)
    if (
        args.stage != "ctx65k"
        or not args.checkpoint
        or args.qk not in (None, QK)
        or args.log_scale not in (None, GROWING)
    ):
        parser.error("Supply a ctx65k checkpoint with growing attention (1.48, 16384, .20, 1)")
    if args.query_adapter or args.depth_ramp or args.uniform_ramp or args.context_scales or args.continuous_cache:
        parser.error("Use the global output intervention alone")
    if args.adapter_sha256 and not args.adapter:
        parser.error("--adapter-sha256 requires --adapter")
    configure_coreweave_s3()
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    scorer, model = _load(args.size, args.checkpoint)
    recipe = None
    adapter_sha256 = None
    if args.adapter:
        storage, path = filesystem_for(args.adapter)
        blob = storage.cat_file(path)
        adapter_sha256 = hashlib.sha256(blob).hexdigest()
        if args.adapter_sha256 and adapter_sha256 != args.adapter_sha256:
            raise ValueError("Adapter archive SHA-256 differs from the requested artifact")
        gains, recipe = unpack_adapter(blob, model, scorer.mesh)
        with jax.set_mesh(scorer.mesh):
            scorer.model = adapted_model(scorer.model, gains)
    digest, examples = measure.read_examples(args.corpus, args.per_source, args.sources)
    groups = measure.grouped_trials(scorer.tokenizer, examples, args.conditions)
    if max(width for width, _ in groups) > WIDTH:
        raise ValueError("Evaluation exceeds the 65K model window")
    measure.warn_if_short_scaled(groups, RAMP_FLOOR)
    rows = measure.measure(
        scorer, groups, args.batch_tokens, num_devices=scorer.mesh.size, token_losses=args.token_losses
    )
    metadata = dict(**model, dataset_hash=digest, adapter_sha256=adapter_sha256, global_adapter=recipe)
    with fs.open(key, "wt") as output:
        for row in rows:
            output.write(json.dumps({**row, **metadata}, allow_nan=False) + "\n")
    print("wrote", len(rows), args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "score"))
    args = parser.parse_args(sys.argv[1:2])
    if args.command == "train":
        _train(sys.argv[2:])
    else:
        _score(sys.argv[2:])


if __name__ == "__main__":
    main()
