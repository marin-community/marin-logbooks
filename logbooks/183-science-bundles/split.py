# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a paper's reported classification accuracy with and without the author's split."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from ecology import RAW_TRAITS, SPECIES
from inputs import check_inputs
from scipy.special import expit

# Kaye et al. (2025), Zenodo 14902740. Read partition indices only, never execute R code.
NOTEBOOK_HASH = "d6236a70dfdbdce6578c47752277c65f78b7808a39b7408be7cdc2b3f3e949c5"
REPEATS = 100
SEED = 183
# Gorman et al. (2014), Table 1. Model 1 per species.
LABELS = ("ADPE", "CHPE", "GEPE")
CORRECT = (39, 17, 34)
SIZES = ((88, 44), (36, 18), (74, 38))


def partitions(path: Path) -> dict[str, list[int]]:
    """Recover 1-based within-species sample numbers from the pinned notebook."""
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != NOTEBOOK_HASH:
        raise ValueError("Notebook has changed")
    hits = re.findall(r"(\w+_(?:train|test))_sample_nums <- c\(([\d,\s]+)\)", contents.decode())
    assert len(hits) == 6
    return {name: list(map(int, values.split(","))) for name, values in hits}


def classified(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> int | None:
    """Fit unpenalized logistic regression by Newton steps. Abstain on unstable fits."""
    scale = x[train].std(axis=0)
    design = np.column_stack([np.ones(len(x)), (x - x[train].mean(axis=0)) / scale])
    z = design[train]
    coef = np.zeros(z.shape[1])
    for _ in range(80):
        prob = expit(z @ coef)
        curvature = z.T @ ((prob * (1 - prob))[:, None] * z)
        if np.linalg.cond(curvature) > 1e12:
            return None
        step = np.linalg.solve(curvature, z.T @ (y[train] - prob))
        coef += step
        if np.max(np.abs(step)) < 1e-10:
            return int(np.sum(((design[test] @ coef) > 0) == y[test]))
    return None


def evaluate(directory: Path, notebook: Path) -> dict:
    """Compare the author's partition against size-matched alternative partitions."""
    check_inputs(directory)
    split = partitions(notebook)
    with (directory / "penguins_raw.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rng = np.random.default_rng(SEED)
    results = {}
    joint = np.ones(REPEATS, dtype=bool)
    stable = np.ones(REPEATS, dtype=bool)
    for species, label, target, sizes in zip(SPECIES, LABELS, CORRECT, SIZES, strict=True):
        source = [r for r in rows if r["Species"].split()[0] == species]
        clutch = [r for r in source if r["Clutch Completion"] == "Yes"]
        measured = [r for r in clutch if all(r[col] not in ("NA", "") for col in RAW_TRAITS)]
        ready = [r for r in measured if r["Sex"] in ("MALE", "FEMALE")]
        ids = [int(r["Sample Number"]) for r in ready]
        assert len(ids) == len(set(ids))
        train = np.array([ids.index(i) for i in split[label + "_train"]])
        test = np.array([ids.index(i) for i in split[label + "_test"]])
        assert (len(train), len(test)) == sizes
        assert sorted(np.concatenate([train, test])) == list(range(len(ready)))
        columns = RAW_TRAITS[:2] if label == "CHPE" else (*RAW_TRAITS[:2], RAW_TRAITS[3])
        x = np.array([[float(r[c]) for c in columns] for r in ready])
        y = np.array([int(r["Sex"] == "FEMALE") for r in ready])
        shifted = []
        for i in range(REPEATS):
            order = rng.permutation(len(ready))
            count = classified(x, y, order[: len(train)], order[len(train) :])
            joint[i] &= count == target
            stable[i] &= count is not None
            if count is not None:
                shifted.append(count)
        results[species] = {
            "n_by_filter": [len(source), len(clutch), len(measured), len(ready)],
            "test_size": len(test),
            "reported_correct": target,
            "author_split_correct": classified(x, y, train, test),
            "alternative_matches": shifted.count(target),
            "alternative_fits": len(shifted),
            "alternative_range": (min(shifted), max(shifted)),
        }
    results["all_three_match"] = int(joint.sum())
    results["all_three_stable"] = int(stable.sum())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, args.notebook), sort_keys=True, indent=2))
