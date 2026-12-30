# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare Blood-generated StableHLO to Levanter and Marin's frozen Snowball head.

Run from the root of the research checkout. The single argument is the directory
written by the pinned blax hlo.main executable. Only load trusted local modules.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as P
from levanter.layers.linear import Linear
from levanter.layers.rms_norm import RmsNorm
from safetensors.numpy import load_file

FIXTURE = Path("vendor/skyrl/skyrl-train/tests/fixtures/grug_training_oracle")
SEEDS = 32
STEPS = 32
TRIALS = 101
FIELDS = ("norm", "projection", "loss", "dscale", "dweight", "dx", "dtarget")
STATE = ("scale", "weight", "loss_sum")
TOLERANCE = 1e-5


def compile_module(directory: Path, stem: str, device: jax.Device):
    """Pass the emitted module directly to XLA without rebuilding a JAX graph."""
    source = (directory / f"{stem}.mlir").read_text()
    return device.client.compile_and_load(source, [device])


def objective(scale, weight, x, target, *, dtype):
    norm = RmsNorm(scale, None, 1e-5, P(None))(x)
    layer = Linear(weight.astype(dtype), None, P(None, None))
    projected = layer(norm.astype(dtype), out_sharding=P(None, None)).astype(jnp.float32)
    return jnp.mean(jnp.square(projected - target)), (norm, projected)


def inspect_step(*args, dtype):
    (loss, (norm, y)), grads = jax.value_and_grad(objective, (0, 1, 2, 3), has_aux=True)(*args, dtype=dtype)
    return norm, y, loss, *grads


def train(scale, weight, total, xs, targets, mask, *, dtype):
    """Run the same updates with native JAX control flow as the control."""

    def body(state, data):
        x, target, active = data

        def update(carry):
            scale, weight, total = carry
            (loss, _), (ds, dw) = jax.value_and_grad(objective, (0, 1), has_aux=True)(
                scale, weight, x, target, dtype=dtype
            )
            return scale - 0.03 * ds, weight - 0.03 * dw, total + loss

        return jax.lax.cond(active, update, lambda carry: carry, state), None

    return jax.lax.scan(body, (scale, weight, total), (xs, targets, mask))[0]


def example(seed: int):
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.5, 1.5, 8).astype("f")
    weight = rng.normal(0, 0.2, (3, 8)).astype("f")
    xs = rng.normal(size=(STEPS, 4, 8)).astype("f")
    xs[0, 0] = 0.0
    xs[0, 1] *= 1e-4
    targets = rng.normal(size=(STEPS, 4, 3)).astype("f")
    return scale, weight, xs, targets


def errors(actual, expected, names):
    """Keep strict failures visible, including a rare failure in a single element."""
    rows = []
    for name, a, b in zip(names, actual, expected, strict=True):
        x, y = np.asarray(a), np.asarray(b)
        assert x.shape == y.shape and x.dtype == y.dtype == np.float32, name
        assert np.isfinite(x).all() and np.isfinite(y).all(), name
        delta = np.abs(x.astype(np.float64) - y)
        relative = np.linalg.norm(delta) / max(1e-12, np.linalg.norm(y.astype(np.float64)))
        failed = int(np.any(delta > TOLERANCE + TOLERANCE * np.abs(y)))
        rows.append((delta.max(), relative, failed))
    return np.asarray(rows)


def report(tag, names, samples):
    data = np.stack(samples)
    for name, values in zip(names, data.transpose(1, 0, 2), strict=True):
        absolute, relative, _ = values.max(axis=0)
        fails = int(values[:, 2].sum())
        print(f"{tag:14} {name:12} abs={absolute:.8g} rel_l2={relative:.8g} outside={fails}/{len(samples)}")
    return int(np.any(data[:, :, 2], axis=1).sum())


def check_head(directory, device):
    with np.load(FIXTURE / "observations.npz") as obs:
        weight = load_file(FIXTURE / "model.safetensors")["lm_head.weight"]
        labels = np.zeros_like(obs["logits"][0])
        labels[np.arange(5), obs["input_ids"][0, 1:]] = 1.0
        args = [weight, obs["hidden.final"][0], labels]
        actual = compile_module(directory, "head", device).execute(jax.device_put(args, device))
        expected = obs["logits"][0], obs["loss"], obs["gradient.lm_head.weight"]
        print("loss from frozen oracle and blax", float(expected[1]), float(actual[1]))
        names = ("logits", "loss", "dhead")
        return report("fixture", names, [errors(actual, expected, names)])


def check_layers(directory, device, tag, dtype):
    run = compile_module(directory, tag, device)
    ref = jax.jit(lambda *args: inspect_step(*args, dtype=dtype))
    samples = []
    for seed in range(SEEDS):
        scale, weight, xs, targets = example(seed)
        args = jax.device_put([scale, weight, xs[0], targets[0]], device)
        samples.append(errors(run.execute(args), ref(*args), FIELDS))
    return report(tag, FIELDS, samples)


def masked_inputs(seed, length):
    scale, weight, xs, targets = example(seed)
    indices = np.arange(length)
    mask = (indices + seed) % 3 != 1
    if seed == 0:
        mask[:] = False
    if seed == 1:
        mask[:] = True
    xs[:length][~mask] = np.nan
    targets[:length][~mask] = np.nan
    return [scale, weight, np.float32(0), xs[:length], targets[:length], mask]


def time_call(fn: Callable, args) -> float:
    start = perf_counter_ns()
    jax.block_until_ready(fn(args))
    return (perf_counter_ns() - start) / 1000


def timing_pair(tag, device, run, lowered, args):
    """Give both programs the same raw PJRT execution interface, inputs and synchronization."""
    start = perf_counter_ns()
    control = device.client.compile_and_load(lowered, [device])
    reference_compile = (perf_counter_ns() - start) / 1e6
    compiled = [run, control]
    times = [[], []]
    for i in range(TRIALS + 10):
        for j in (i % 2, 1 - i % 2):
            elapsed = time_call(compiled[j].execute, args)
            if i >= 10:
                times[j].append(elapsed)
    print(f"{tag} JAX module compile/load {reference_compile:.2f} ms")
    for name, values in zip(("Blood", "JAX"), times, strict=True):
        print(f"{tag} {name} PJRT microseconds median={median(values):.2f} p90={np.percentile(values, 90):.2f}")


def check_fold(directory, device, tag, dtype):
    ref = jax.jit(lambda *args: train(*args, dtype=dtype))
    failures = 0
    for length in (1, 8, STEPS):
        stem = f"{tag}-{length}"
        source = (directory / f"{stem}.mlir").read_text()
        start = perf_counter_ns()
        run = device.client.compile_and_load(source, [device])
        print(f"{stem} Blood module compile/load {(perf_counter_ns() - start) / 1e6:.2f} ms")
        samples = []
        for seed in range(SEEDS):
            args = jax.device_put(masked_inputs(seed, length), device)
            observed = run.execute(args)
            samples.append(errors(observed, ref(*args), STATE))
            if not np.any(args[-1]):
                for a, b in zip(observed, args[:3], strict=True):
                    np.testing.assert_array_equal(a, b)
        failures += report(stem, STATE, samples)
        if length == STEPS:
            args = jax.device_put(masked_inputs(1, STEPS), device)
            lowered = ref.lower(*args).as_text("stablehlo")
            timing_pair(stem, device, run, lowered, args)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    device = jax.devices("cpu")[0]
    print(f"JAX {jax.__version__}, NumPy {np.__version__}, {device}")
    with jax.set_mesh(jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,), devices=[device])):
        failures = check_head(directory, device)
        for tag, dtype in (("f32", jnp.float32), ("bf16", jnp.bfloat16)):
            failures += check_layers(directory, device, tag, dtype)
            failures += check_fold(directory, device, tag, dtype)
    print("comparisons outside tolerance", failures)
    raise SystemExit(int(failures > 0))


if __name__ == "__main__":
    main()
