"""One-rank H100 KV write diagnostic for the 24-context AgentX profile."""
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np


def update_one(pages, writes, values):
    return pages.at[writes].set(values, mode="drop", wrap_negative_indices=False)


def update_bank(bank, writes, values, layer):
    current = jax.lax.dynamic_index_in_dim(bank, layer, keepdims=False)
    current = update_one(current, writes, values)
    return jax.lax.dynamic_update_index_in_dim(bank, current, layer, axis=0)


def update_flat(bank, writes, values, layer):
    flat = bank.reshape(-1, *bank.shape[2:])
    return update_one(flat, layer * bank.shape[1] + writes, values).reshape(bank.shape)


def measure(name, update, initial, args, verify):
    compiled = jax.jit(update, donate_argnums=0).lower(initial, *args).compile()
    data = initial
    durations = []
    for i in range(42):
        start = time.perf_counter()
        data = compiled(data, *args)
        data.block_until_ready()
        if i >= 7:
            durations.append(1e3 * (time.perf_counter() - start))
    verify(data)
    memory = compiled.memory_analysis()
    print(json.dumps(dict(arm=name, median_ms=statistics.median(durations), temp_bytes=memory.temp_size_in_bytes,
                          alias_bytes=memory.alias_size_in_bytes, hbm_bytes=data.nbytes)), flush=True)
    data.delete()


def run(layers, pages):
    rows = pages * 128
    layer = layers // 2
    writes = jnp.arange(8, dtype=jnp.int32) * 128 + 7
    values = jnp.ones((8, 10, 128), jnp.bfloat16)
    print(json.dumps(dict(layers=layers, pages=pages)), flush=True)

    def verify_one(data):
        np.testing.assert_array_equal(data[writes], values)
        np.testing.assert_array_equal(data[writes + 1], 0)

    def verify_bank(data):
        np.testing.assert_array_equal(data[layer, writes], values)
        np.testing.assert_array_equal(data[layer, writes + 1], 0)
        np.testing.assert_array_equal(data[layer + 1, writes], 0)

    measure("per-layer", update_one, jnp.zeros((rows, 10, 128), jnp.bfloat16), (writes, values), verify_one)
    initial = jnp.zeros((layers, rows, 10, 128), jnp.bfloat16)
    measure("static-bank", lambda b, w, v: update_bank(b, w, v, layer), initial, (writes, values), verify_bank)
    for name, update in (("dynamic-bank", update_bank), ("flat", update_flat)):
        initial = jnp.zeros((layers, rows, 10, 128), jnp.bfloat16)
        measure(name, update, initial, (writes, values, jnp.int32(layer)), verify_bank)


if __name__ == "__main__":
    assert len(jax.devices()) == 1 and "H100" in jax.devices()[0].device_kind
    run(7, 3072)
    run(19, 1024)
