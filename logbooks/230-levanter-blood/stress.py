# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Search for precision-boundary counterexamples and test split execution."""

import argparse
import io
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare import FIELDS, STATE, STEPS, TOLERANCE, compile_module, errors, example, inspect_step, report
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as P
from levanter.layers.linear import Linear
from levanter.layers.rms_norm import RmsNorm

SEED_COUNT = 4096
SPLITS = 4
PROBE_COUNT = 128


@jax.jit
def precision_controls(scale, weight, x):
    """Localize any change to normalization arithmetic or the BF16 conversion boundary."""
    norm = RmsNorm(scale, None, 1e-5, P(None))
    layer = Linear(weight.astype(jnp.bfloat16), None, P(None, None))

    def project(h):
        return layer(h.astype(jnp.bfloat16), out_sharding=P(None, None)).astype(jnp.float32)

    mean = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    reciprocal = x * (1.0 / jnp.sqrt(mean + 1e-5)) * scale
    return project(norm(x)), project(reciprocal), project(norm(x.astype(jnp.bfloat16)))


def disagrees(lhs, rhs):
    return not np.allclose(lhs, rhs, atol=TOLERANCE, rtol=TOLERANCE)


def search(directory, device, tag, dtype):
    run = compile_module(directory, tag, device)
    ref = jax.jit(lambda *args: inspect_step(*args, dtype=dtype))
    samples = []
    projection_misses = []
    controls = np.zeros(3, dtype=int)
    for seed in range(SEED_COUNT):
        scale, weight, xs, targets = example(seed)
        args = jax.device_put([scale, weight, xs[0], targets[0]], device)
        actual = run.execute(args)
        expected = ref(*args)
        sample = errors(actual, expected, FIELDS)
        samples.append(sample)
        if sample[1, 2]:
            projection_misses.append(seed)
        if tag == "bf16" and (seed < PROBE_COUNT or sample[1, 2]):
            standard, reciprocal, earlier = precision_controls(*args[:3])
            if seed < PROBE_COUNT:
                controls += [disagrees(actual[1], result) for result in (standard, reciprocal, earlier)]
            if sample[1, 2] and len(projection_misses) <= 5:
                print(
                    "miss",
                    seed,
                    "differs from standard, reciprocal, earlier",
                    [disagrees(actual[1], result) for result in (standard, reciprocal, earlier)],
                )
    if tag == "bf16":
        print("first", PROBE_COUNT, "vs standard, reciprocal, earlier", *controls)
    print("projection misses (first 20)", projection_misses[:20])
    return report(tag, FIELDS, samples)


def restart(directory, device, tag):
    """Round-trip all three carry arrays through host memory after every eight steps."""
    full = compile_module(directory, f"{tag}-{STEPS}", device)
    size = STEPS // SPLITS
    segment = compile_module(directory, f"{tag}-{size}", device)
    for seed in range(PROBE_COUNT):
        scale, weight, xs, targets = example(seed)
        mask = np.ones(STEPS, dtype=bool)
        initial = [scale, weight, np.float32(0)]
        data = [xs, targets, mask]
        expected = full.execute(jax.device_put(initial + data, device))
        state = initial
        for start in range(0, STEPS, size):
            part = [x[start : start + size] for x in data]
            outputs = segment.execute(jax.device_put(state + part, device))
            buffer = io.BytesIO()
            np.savez(buffer, **dict(zip(STATE, map(np.asarray, outputs), strict=True)))
            buffer.seek(0)
            with np.load(buffer) as loaded:
                state = [loaded[name] for name in STATE]
        for x, y in zip(state, expected, strict=True):
            np.testing.assert_array_equal(x, y)
    print(tag, "split executions equal", PROBE_COUNT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    device = jax.devices("cpu")[0]
    with jax.set_mesh(jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,), devices=[device])):
        for tag, dtype in (("f32", jnp.float32), ("bf16", jnp.bfloat16)):
            count = search(directory, device, tag, dtype)
            print(tag, "seeds outside tolerance", count)
            restart(directory, device, tag)


if __name__ == "__main__":
    main()
