# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Paired regression differences with percentile intervals clustered by problem."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.post_training.pedagogical_rl.regression import Example, dataset


def predictions(log: Path, examples: list[Example]) -> list[float]:
    rows = [json.loads(line.split("result ", 1)[1]) for line in log.read_text().splitlines() if 'result {"id":' in line]
    assert len(rows) == len(examples)
    assert all(r["role"] == "student" and r["budget"] == 2048 for r in rows)
    assert {r["id"]: r["gold"] for r in rows} == {x.id: x.score for x in examples}
    by_id = {r["id"]: r["score"] for r in rows}
    return [by_id[x.id] if by_id[x.id] is not None else 0.0 for x in examples]


def paired(reference: list[Path], treatment: list[Path], examples: list[Example]) -> dict:
    """Average seed-specific metrics within each paired resample."""
    groups, ids = np.unique([x.problem for x in examples], return_inverse=True)
    gold = np.array([x.score for x in examples])
    rng = np.random.default_rng(224)
    counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=5000)
    weights = np.vstack((np.ones(len(ids)), counts[:, ids]))
    weights /= weights.sum(axis=1, keepdims=True)
    mean = weights @ gold
    var = weights @ gold**2 - mean**2

    def scores(log: Path) -> np.ndarray:
        y = np.array(predictions(log, examples))
        m = weights @ y
        cov = weights @ (y * gold) - mean * m
        ccc = 2 * cov / (var + weights @ y**2 - m**2 + (mean - m) ** 2)
        nmse = weights @ ((y - gold) ** 2) / var
        return np.stack((ccc, nmse))

    difference = np.mean([scores(p) for p in treatment], axis=0) - np.mean([scores(p) for p in reference], axis=0)
    return {
        "problems": len(groups),
        "delta_ccc": difference[0, 0],
        "delta_nmse": difference[1, 0],
        "intervals": np.quantile(difference[:, 1:], [0.025, 0.975], axis=1).T.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--treatment", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    _, test = dataset()
    print(json.dumps(paired(args.reference, args.treatment, test)))
