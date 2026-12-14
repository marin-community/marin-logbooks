# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare throughput over identical update ranges. Resampling is a sensitivity check on a single trajectory."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

SEED = 20261020
DRAWS = 10_000


def rates(steps):
    """Always divide sums. Slow updates and large batches both matter."""
    seconds = sum(s["seconds"] for s in steps)
    n = sum(s["tokens"] for s in steps)
    nz = sum(s["nonzero_adv"] for s in steps)
    return dict(
        tokens=n,
        nonzero=nz,
        seconds=seconds,
        tokens_s=n / seconds,
        nonzero_s=nz / seconds,
        wait_fraction=sum(s["wait"] for s in steps) / seconds,
        max_wait=max(s["wait"] for s in steps),
        ranks=min(s["verified_ranks"] for s in steps),
        max_age=max(s["oldest"] for s in steps),
        known_outcomes=sum(s["outcomes"]["known"] for s in steps),
        unavailable=sum(s["outcomes"]["grade"].get("unavailable", 0) for s in steps),
    )


def sensitivity(a, b, block, paired, draws):
    """Move whole contiguous blocks. Aligned starts test shared phases, independent starts allow timing differences."""
    rng = np.random.default_rng(SEED)
    n = len(a)
    assert len(b) == n and 0 < block < n

    def indices():
        starts = rng.integers(n, size=(draws, (n + block - 1) // block))
        return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]

    def throughput(steps, order):
        tokens, seconds = (np.array([x[field] for x in steps]) for field in ("tokens", "seconds"))
        return tokens[order].sum(axis=1) / seconds[order].sum(axis=1)

    i = indices()
    ratio = throughput(a, i) / throughput(b, i if paired else indices())
    return np.quantile(ratio, [0.025, 0.5, 0.975]).tolist()


def compare(inputs, *, draws=DRAWS):
    names = list(inputs)
    assert len(names) > 1 and len(set(d["attempt"] for d in inputs.values())) == len(inputs)
    n = min(len(x["steps"]) for x in inputs.values())
    assert n >= 8
    common = None
    steps = {}
    summary = {}
    for name, arm in inputs.items():
        settings = {k: v for k, v in arm["settings"].items() if k not in ("refill", "limit", "top_k")}
        if common is None:
            common = settings
        assert common == settings
        selected = arm["steps"][:n]
        assert [s["step"] for s in selected] == list(range(1, n + 1))
        steps[name] = selected[1:]
        summary[name] = dict(
            attempt=arm["attempt"],
            settings=arm["settings"],
            partial=arm["partial"],
            cold=rates(selected[:1]),
            all=rates(selected),
            warm=rates(selected[1:]),
            early=rates(selected[1:8]),
            late=rates(selected[8:]) if n > 8 else None,
            windows=[rates(selected[i : i + 4]) for i in range(0, n, 4)],
            warm_to={i: rates(selected[1:i])["tokens_s"] for i in range(2, n + 1)},
        )
    contrasts = {}
    for a, b in combinations(names, 2):
        ratios = {
            phase: summary[a][phase]["tokens_s"] / summary[b][phase]["tokens_s"]
            for phase in ("all", "warm", "early", "late")
            if summary[a][phase]
        }
        blocks = {
            f"{block}_{'aligned' if paired else 'independent'}": sensitivity(steps[a], steps[b], block, paired, draws)
            for block in (4, 8)
            if block < n - 1
            for paired in (False, True)
        }
        contrasts[f"{a}_over_{b}"] = dict(ratio=ratios, warm_block_quantiles=blocks)
    peak = max(x["warm"]["tokens_s"] for x in summary.values())
    return dict(
        through=n,
        arms=summary,
        ratios=contrasts,
        at_least_95pct_warm=[k for k, x in summary.items() if x["warm"]["tokens_s"] >= 0.95 * peak],
        sensitivity=dict(draws=draws, seed=SEED, percentiles=[2.5, 50, 97.5], unit="consecutive warm updates, circular"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", required=True, metavar=("NAME", "MEASURE_JSON"))
    args = parser.parse_args()
    inputs = {name: json.loads(Path(path).read_bytes()) for name, path in args.arm}
    assert len(inputs) == len(args.arm)
    print(json.dumps(compare(inputs), allow_nan=False, indent=2, sort_keys=True))
