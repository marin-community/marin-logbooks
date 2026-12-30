# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cost to construct textual StableHLO for the 32-step BF16 test without compiling it."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import jax
import jax.numpy as jnp
from compare import STEPS, masked_inputs, train
from jax.sharding import AxisType

WARMUPS = 5
BUILDS = 35


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blood_times", type=Path, help="stderr from the release executable with --graph-time")
    args = parser.parse_args()
    rows = [list(map(int, row.split())) for row in args.blood_times.read_text().splitlines()]
    assert len(rows) == BUILDS
    timings = []
    device = jax.devices("cpu")[0]
    with jax.set_mesh(jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,), devices=[device])):
        sample = jax.device_put(masked_inputs(1, STEPS), device)
        for _ in range(BUILDS):
            jax.clear_caches()
            start = perf_counter_ns()
            lowered = jax.jit(lambda *xs: train(*xs, dtype=jnp.bfloat16)).lower(*sample)
            text = lowered.as_text("stablehlo")
            timings.append((perf_counter_ns() - start, len(text.encode())))
    for label, values in (("Blood", rows), ("JAX", timings)):
        measured = [duration / 1e6 for duration, _ in values[WARMUPS:]]
        print(label, "median ms", median(measured), "range ms", min(measured), max(measured), "bytes", values[-1][1])


if __name__ == "__main__":
    main()
