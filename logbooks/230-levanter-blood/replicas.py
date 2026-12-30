# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise Blood all-reduces on two explicit PJRT devices. Require the requested backend."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare import SEEDS, errors, example, report
from jax.sharding import AxisType, NamedSharding
from jax.sharding import PartitionSpec as P
from jaxlib import xla_client
from levanter.layers.linear import Linear
from levanter.layers.rms_norm import RmsNorm

FIELDS = ("count", "loss", "dscale", "dweight")
COUNTS = ((0, 0), (0, 4), (1, 3), (3, 1), (2, 2), (4, 4))


def local_mean(scale, weight, x, target, mask, dtype):
    """Compute a masked mean before differentiating, with zero for an empty batch."""

    def loss(s, w):
        norm = RmsNorm(s, None, 1e-5, P(None))(x)
        layer = Linear(w.astype(dtype), None, P(None, None))
        y = layer(norm.astype(dtype), out_sharding=P(None, None)).astype(jnp.float32)
        return jnp.sum(mask * (y - target) ** 2) / jnp.maximum(3.0 * mask.sum(), 1.0)

    value, (ds, dw) = jax.value_and_grad(loss, (0, 1))(scale, weight)
    return value, ds, dw


def oracle(scale, weight, xs, targets, masks, dtype):
    """Contrast weighting two local derivatives with differentiating one full batch."""
    parts = [local_mean(scale, weight, xs[i], targets[i], masks[i], dtype) for i in range(2)]
    counts = masks.sum(axis=(1, 2))
    total = counts.sum()
    weighted = tuple((a * counts[0] + b * counts[1]) / jnp.maximum(total, 1.0) for a, b in zip(*parts, strict=True))
    full = local_mean(scale, weight, xs.reshape(8, 8), targets.reshape(8, 3), masks.reshape(8, 1), dtype)
    return (total, *weighted), (total, *full)


def trial(directory, devices, stem, dtype, seeds):
    opts = xla_client.CompileOptions()
    opts.num_replicas = 2
    module = (directory / f"{stem}.mlir").read_text()
    exe = devices[0].client.compile_and_load(module, devices, opts)
    if list(exe.local_devices()) != devices:
        raise RuntimeError(f"Unexpected device order {exe.local_devices()}")
    mesh = jax.make_mesh((2,), ("replica",), devices=devices)
    split = NamedSharding(mesh, P("replica"))
    shared = NamedSharding(mesh, P())
    reference = jax.jit(lambda *args: oracle(*args, dtype=dtype))
    weighted_samples, full_samples = [], []
    for left, right in COUNTS:
        group = []
        masks = (np.arange(4)[None, :] < np.array([[left], [right]])).astype("f")[:, :, None]
        for seed in seeds:
            scale, weight, xs, targets = example(seed)
            xs, targets = xs[1:3], targets[1:3]
            args = [
                jax.device_put(scale, shared),
                jax.device_put(weight, shared),
                jax.device_put(xs.reshape(8, 8), split),
                jax.device_put(targets.reshape(8, 3), split),
                jax.device_put(masks.reshape(8, 1), split),
            ]
            shards = exe.execute_sharded(args).disassemble_into_single_device_arrays()
            for a, b in shards:
                np.testing.assert_array_equal(a, b)
            actual = [a for a, _ in shards]
            inputs = jax.device_put([scale, weight, xs, targets, masks], devices[0])
            weighted, full = reference(*inputs)
            weighted_samples.append(errors(actual, weighted, FIELDS))
            vs_full = errors(actual, full, FIELDS)
            full_samples.append(vs_full)
            group.append(vs_full[-1, 2])
        print(f"{stem} rows {left}+{right} vs full batch dweight outside {int(sum(group))}/{len(seeds)}")
    misses = report(f"{stem} weighted", FIELDS, weighted_samples)
    full_misses = report(f"{stem} full", FIELDS, full_samples)
    print(stem, "outside by case, weighted vs full", misses, full_misses)
    return full_misses if stem in ("bf16-global", "bf16-wide") else misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu", "tpu"), required=True)
    parser.add_argument(
        "--global-result", choices=("bf16", "f32"), required=True, help="Round the global weight gradient or keep FP32"
    )
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    if args.seeds < 1 or args.seed_start < 0:
        parser.error("Use a positive number of seeds and a nonnegative starting seed")
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    devices = jax.local_devices(backend=args.backend)[:2]
    if len(devices) != 2 or any(d.platform != args.backend for d in devices):
        raise RuntimeError(f"Need two local {args.backend} devices, got {devices}")
    print(jax.__version__, devices, [d.device_kind for d in devices])
    with jax.set_mesh(jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,), devices=devices[:1])):
        failures = trial(args.directory, devices, "f32-replicas", jnp.float32, seeds)
        failures += trial(args.directory, devices, "bf16-replicas", jnp.bfloat16, seeds)
        stem = "bf16-global" if args.global_result == "bf16" else "bf16-wide"
        failures += trial(args.directory, devices, stem, jnp.bfloat16, seeds)
    raise SystemExit(int(failures > 0))


if __name__ == "__main__":
    main()
