# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate intact loss and routed ablations using one observation per fresh seed pair."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

PRIMARY = ("resequal", "ressig", "local3")
SECONDARY = ("reslin", "resrev", "resfloor", "local16", "local1k", "llal", "shift128", "width128")
STEPS = (512, 1536, 3072, 5120)


# From the training logs. Steps refer to successive attempts of a single seed.
NONFINITE = {("shift128", 10): [321], ("shift128", 11): [231, 2692], ("shift128", 14): [2856]}
TERMINAL_FAILURES = {("shift128", 11)}


def run_name(arm: str, seed: int) -> str:
    prefix = "mdu" if arm in ("width128", "width256") and seed <= 10 else "mdh"
    return f"{prefix}-confirm-{arm}-s{seed}-1223"


def values(folder: Path, arm: str, seed: int, step: int) -> dict[str, float]:
    """Read one complete summary, including only real neurons in the denominator."""
    return probe_values(folder, run_name(arm, seed), arm, step, late=False)


def probe_values(folder: Path, run: str, arm: str, step: int, *, late: bool) -> dict[str, float]:
    """Check the identity, assignments and all losses before reducing a probe."""
    doc = json.loads((folder / f"{run}-{step}.json").read_text())
    assert doc["run"] == run and doc["step"] == step
    stats, losses = doc["stats"], doc["losses"]
    assert not any(stats["drops"])
    experts = [128] * 8 + [512] * 16 if arm == "shift128" else [384] * 24
    assert list(map(len, stats["counts"])) == experts
    assert all(sum(bins) == 262144 for bins in stats["counts"])
    neurons = np.array(experts) * ([128] * 8 + [320] * 16 if arm == "width128" else 256)
    dead = np.array(stats["below03"])
    assert np.all((dead >= 0) & (dead <= neurons))
    all_losses = np.asarray(list(losses.values()))
    assert all_losses.shape == (162, 128) and np.isfinite(all_losses).all() and np.all(all_losses > 0)
    intact = np.asarray(losses["0:0"])
    isolated = np.stack([losses[f"{i}:{i + 3}"] for i in (0, 3, 6, 9)])
    result = {
        "intact": float(intact.mean()),
        "web": float(intact[:64].mean()),
        "code": float(intact[64:].mean()),
        "muted3": float((losses["0:3"] - intact).mean()),
        "iso12": float((isolated - intact).mean()),
        "low12": float(100 * dead[:12].sum() / neurons[:12].sum()),
        "low": float(100 * dead.sum() / neurons.sum()),
    }
    if late:
        result["late6"] = float((losses["18:24"] - intact).mean())
        result["late_single"] = float(np.mean([losses[f"{i}:{i + 1}"] - intact for i in range(12, 24)]))
    return result


def pairs(folder: Path, arm: str, ref: str, step: int, *, partial: bool) -> dict:
    """Use Bonferroni intervals for the primary family and label all other comparisons separately."""
    primary = ref == "resbase" and arm in PRIMARY
    target = 28 if arm in PRIMARY else 16
    records = []
    failed = []
    for seed in range(5, target + 5):
        if any((k, seed) in TERMINAL_FAILURES for k in (arm, ref)):
            failed.append(seed)
            continue
        if partial and not all((folder / f"{run_name(k, seed)}-{step}.json").is_file() for k in (arm, ref)):
            continue
        trial, control = (values(folder, k, seed, step) for k in (arm, ref))
        records.append(dict(seed=seed, trial=trial, control=control))
    incidents = [dict(arm=k, seed=seed, steps=steps) for (k, seed), steps in NONFINITE.items() if k in (arm, ref)]
    result = dict(arm=arm, ref=ref, target=target, primary=primary, records=records, failed=failed, incidents=incidents)
    if len(records) < 2:
        return result
    n = len(records)
    delta = np.array([r["trial"]["intact"] - r["control"]["intact"] for r in records])
    half = t.ppf(1 - 0.025 / (3 if primary else 1), n - 1) * delta.std(ddof=1) / np.sqrt(n)
    result.update(mean=float(delta.mean()), half=float(half), wins=int((delta < 0).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--partial", action="store_true", help="Show complete pairs so far for monitoring.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    comparisons = [(k, "width256" if k == "width128" else "resbase") for k in PRIMARY + SECONDARY]
    comparisons.insert(3, ("ressig", "resequal"))
    summaries = [pairs(args.folder, a, b, 5120, partial=args.partial) for a, b in comparisons]
    for row in summaries:
        n = len(row["records"])
        if n > 1:
            print(row["arm"], row["ref"], n, row["wins"], f"{row['mean']:+.6f} ± {row['half']:.6f}")
    if args.output:
        args.output.write_text(json.dumps(summaries, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
