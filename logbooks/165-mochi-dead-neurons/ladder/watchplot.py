"""Recover gain RMS and gradient norm ratios from the 32-layer run's layerwise watch points."""

import json
from pathlib import Path

import numpy as np


def watch_rows(path):
    rows = json.loads(Path(path).read_text())
    assert [r["global_step"] for r in rows] == list(range(0, 33001, 10))

    def series(prefix, layer, suffix):
        return np.array([r[f"{prefix}/norm/stacked_blocks.{layer}.{suffix}"] for r in rows])

    def grad(layer, suffix):
        return series("grad", layer, suffix) / series("grad", 16, suffix)

    outputs = []
    for layer in [0, 1, 2]:
        gain = series("params", layer, "mlp.latent_norm.weight") / 32
        routed = grad(layer, "mlp.expert_mlp.w_down")
        shared = grad(layer, "shared.0.w_down")
        assert np.isfinite([gain, routed, shared]).all()
        trace = []
        for i in range(0, len(rows)):
            if i > 120 and (i % 5 or (i > 600 and i % 20)):
                continue
            window = slice(max(1, i - 5), i + 6)
            trace.append(
                [i * 10, *[round(float(x), 6) for x in [gain[i], np.median(routed[window]), np.median(shared[window])]]]
            )
        outputs.append(trace)
    return outputs
