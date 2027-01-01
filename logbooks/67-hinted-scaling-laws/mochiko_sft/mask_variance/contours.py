# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Inspect zero-hint discontinuities and inverse hint slopes without extending observed ranges."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import LABELS
from panel import HERE, C

H = np.arange(11) / 10
LEVELS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def crossings(scores, level):
    """Retain every crossing, including descending segments. A flat interval contributes its ends."""
    out = set()
    for x, y, a, b in zip(H[:-1], H[1:], scores[:-1], scores[1:], strict=True):
        if a == level:
            out.add(x)
        if b == level:
            out.add(y)
        if min(a, b) < level < max(a, b):
            out.add(x + (level - a) * (y - x) / (b - a))
    return sorted(out)


def inverse(scores, level):
    roots = crossings(scores, level)
    return roots[0] if len(roots) == 1 else np.nan


def diagnostics(a):
    values = {}
    for t in [0.50, 0.55, 0.60, 0.65]:
        x, y, z = [inverse(row, t) for row in a[-3:]]
        early = (x - y) / (C[4] - C[3])
        late = (y - z) / (C[5] - C[4])
        values[f"near_{t}"] = early
        values[f"far_{t}"] = late
        values[f"slowdown_{t}"] = early - late
    for i in (3, 4, 5):
        values[f"weak_minus_zero_{LABELS[i]}"] = a[i, 1] - a[i, 0]
    for i in (4, 5):
        for h in range(11):
            values[f"{LABELS[i]}_h{h}"] = (inverse(a[i - 1], a[i, h]) - H[h]) / (C[i] - C[i - 1])
    return values


def run(root, prefix):
    data = np.load(root / "masks" / f"{prefix}main.npz")
    archive = data["old"]
    values = archive.copy()
    values[:-1, 1:-1] = data["table"].mean((-1, -2))
    a = values.mean(-1)
    fitted = pd.read_csv(HERE / f"{prefix}main-point.csv").iloc[-1]
    rate = fitted.capability_slope / fitted.hint_slope
    print("Fitted exchange rate", rate)
    rows = []
    for kind, panel in [("multiple", a), ("original", archive.mean(-1))]:
        for t in LEVELS:
            for name, c, row in zip(LABELS, C, panel, strict=True):
                roots = crossings(row, t)
                rows.append(
                    dict(
                        panel=kind,
                        target=t,
                        model=name,
                        log_compute=c,
                        hint=roots[0] if len(roots) == 1 else np.nan,
                        crossings=len(roots),
                        all_roots=" ".join(map(str, roots)),
                    )
                )
    pd.DataFrame(rows).to_csv(HERE / f"{prefix}crossings.csv", index=False)
    pd.DataFrame(a, index=LABELS, columns=H).to_csv(HERE / f"{prefix}surface.csv")
    rng = np.random.default_rng(6711)
    weights = rng.multinomial(655, np.full(655, 1 / 655), size=2000) / 655
    panels = (weights @ values.reshape(-1, 655).T).reshape(-1, 6, 11)
    samples = pd.DataFrame([diagnostics(p) for p in panels])
    report = pd.DataFrame(
        {
            "estimate": pd.Series(diagnostics(a)),
            "lo": samples.quantile(0.025),
            "hi": samples.quantile(0.975),
            "valid": samples.count(),
            "original": pd.Series(diagnostics(archive.mean(-1))),
        }
    )
    report.to_csv(HERE / f"{prefix}rates.csv")
    print(report.round(4).to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
