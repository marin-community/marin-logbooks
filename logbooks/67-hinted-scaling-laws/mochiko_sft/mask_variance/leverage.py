# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Retrospective sensitivity of the same five-model law to groups of training cells."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import fit_joint_law
from panel import HERE, C


def refit(task):
    panel, cells, name, keep = task
    i, h = np.nonzero(keep[:, 1:])
    i = np.r_[i, np.flatnonzero(keep[:, 0])]
    h = np.r_[h + 1, np.zeros(keep[:, 0].sum(), dtype=int)]
    law = fit_joint_law(C[i], h / 10, cells[i, h])
    y = float(law.predict(C[-1], 0))
    return dict(
        panel=panel,
        change=name,
        cells=len(i),
        forecast=y,
        actual=cells[-1, 0],
        error=y - cells[-1, 0],
        rate=law.capability_slope / law.hint_slope,
        d2048_fit=float(law.predict(C[4], 0)),
    )


def run(prefix):
    i, h = np.indices((5, 11))
    conditions = {
        "all": i < 5,
        "omit 10%": h != 1,
        "omit 10-20%": (h == 0) | (h > 2),
        "omit 10-30%": (h == 0) | (h > 3),
        "omit 40-60%": (h < 4) | (h > 6),
        "omit 70-100%": h < 7,
        "omit d2048": i < 4,
        "add d2048 unhinted only": (i < 4) | (h == 0),
        "add d2048 hinted only": (i < 4) | (h > 0),
        "omit d2048 10-30%": (i < 4) | (h == 0) | (h > 3),
        "omit d2048 40-60%": (i < 4) | (h < 4) | (h > 6),
        "omit d2048 70-100%": (i < 4) | (h < 7),
    }
    multi = pd.read_csv(HERE / f"{prefix}surface.csv", index_col=0).to_numpy()
    original = multi.copy()
    original[:5] = pd.read_csv(HERE / f"{prefix}main-cells.csv").archive.to_numpy().reshape(5, 11)
    tasks = [
        (panel, a, name, mask)
        for panel, a in [("multi", multi), ("original", original)]
        for name, mask in conditions.items()
    ]
    with ProcessPoolExecutor(4) as pool:
        rows = pd.DataFrame(pool.map(refit, tasks))
    rows.to_csv(HERE / f"{prefix}leverage.csv", index=False)
    print(rows.pivot(index="change", columns="panel", values="forecast").round(5))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "")
