# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read per-prompt Newton corrections and combine each longer cap with fitted 4K predictions."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .analysis import Key, Score
from .conditional_ensemble import BLEND_ARMS, RULE, _token_losses
from .conditional_report import TEMPERATURE
from .history_ensemble import causal_bits

FEATURES = ("global_positive", "global_negative", "conditional_positive", "conditional_negative")
HOLDOUT = 512
RIDGES = (64, 256)


def _read(path: Path, base: dict[Key, Score], coefficient: float):
    native, corrected = _token_losses(path, base, guard=0, temperature=TEMPERATURE)
    fixed = corrected[BLEND_ARMS[coefficient]]
    fitted = {ridge: {} for ridge in RIDGES}
    params = {}
    with path.open() as rows:
        for row in map(json.loads, rows):
            key = row["source"], row["uid"], row["condition"]
            if "newton" not in row:
                raise ValueError(f"Expected prompt_newton scores for {key} in {path}")
            data = row["newton"]
            bank = max(0, row["prompt_tokens"] - 1 - HOLDOUT)
            if (
                data["coefficient"] != coefficient
                or tuple(data["ridges"]) != RIDGES
                or tuple(data["features"]) != FEATURES
                or data["bank"] != bank
                or data["labels"] != (HOLDOUT if bank else 0)
            ):
                raise ValueError(f"Different calibration settings for {key}")
            theta = np.asarray(data["theta"], dtype=np.float64)
            changes = np.asarray(data["token_delta_bits"], dtype=np.float64)
            totals = np.asarray(data["delta_bits"], dtype=np.float64)
            if (
                theta.shape != (len(RIDGES), len(FEATURES))
                or not np.isfinite(theta).all()
                or np.any((theta < 0) | (theta > 0.5))
                or changes.shape != (base[key].n_tokens, len(RIDGES))
                or not np.isfinite(changes).all()
                or totals.shape != (len(RIDGES),)
                or not np.allclose(changes.sum(axis=0), totals, atol=1e-8, rtol=1e-10)
            ):
                raise ValueError(f"Invalid Newton parameters or losses for {key}")
            params[key] = (theta, bank > 0)
            for i, ridge in enumerate(RIDGES):
                bits = native[key] + changes[:, i]
                at_prior = np.all(theta[i] == coefficient)
                if not bank and not at_prior:
                    raise ValueError(f"Changed parameters without a calibration bank for {key}")
                if at_prior and not np.array_equal(bits, fixed[key]):
                    raise ValueError(f"Prior prediction differs from the fixed correction for {key}")
                fitted[ridge][key] = bits
    return native, fixed, fitted, params


def _policy(base, losses):
    result = {}
    for key, row in base.items():
        bits = losses[key]
        if row.condition != "4k":
            short = losses[row.source, row.uid, "4k"]
            bits = causal_bits(np.stack((short, bits)), RULE)[1]
        result[key] = replace(row, bits=float(bits.sum()))
    return result
