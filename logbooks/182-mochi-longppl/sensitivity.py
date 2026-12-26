# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exploratory sensitivity to unusually easy and unequally difficult 4K continuations."""

import argparse
import json
from pathlib import Path

import numpy as np

from .paired import _estimate, analysis


def sensitivity(qwen: Path, mochi: Path, source: str) -> dict:
    """Recompute the paired whole-target gaps on preselected groups of documents."""
    q = analysis._select(qwen, ["4k"], [source])
    m = analysis._select(mochi, ["4k"], [source])
    analysis._check_match(q, m)
    uids = sorted({k[1] for k in q})
    sizes = np.array([q[source, uid, "4k"].n_bytes for uid in uids])
    loss = np.array([[rows[source, uid, cap].bits for rows in (q, m) for cap in ("4k", "full")] for uid in uids])
    local = loss[:, [0, 2]] / sizes[:, None]
    out = {"easy_counts": (local < 0.05).sum(0).tolist()}
    for label, mask in (
        ("all", np.ones(len(loss), dtype=bool)),
        ("harder", local.min(1) >= 0.05),
        ("similar", np.abs(local[:, 0] - local[:, 1]) <= 0.1),
    ):
        n = int(mask.sum())
        if not n:
            raise ValueError("No documents survived the filter")
        rng = np.random.default_rng([analysis.SEED, analysis.NATURAL.index(source)])
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), analysis.RESAMPLES)])
        qr, qf, mr, mf = ((w @ loss[mask]) / (w @ sizes[mask])[:, None]).T
        out[label] = dict(
            n=n,
            local_gap=_estimate(qr - mr),
            full_gap=_estimate(qf - mf),
            qwen_gain=_estimate(qr - qf),
            mochi_gain=_estimate(mr - mf),
            gain_gap=_estimate((qr - qf) - (mr - mf)),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["book", "code"])
    parser.add_argument("qwen", type=Path)
    parser.add_argument("mochi", type=Path)
    args = parser.parse_args()
    print(json.dumps(sensitivity(args.qwen, args.mochi, args.source)))


if __name__ == "__main__":
    main()
