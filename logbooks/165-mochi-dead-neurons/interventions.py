# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize five matched seeds from local <run>-<step>.json copies of the probe summaries."""

import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = range(5)
ARMS = ("base", "local16", "local3", "local1k", "llal", "shift128")
RESIDUAL_ARMS = ("resbase", "reslin", "ressig", "resfloor", "resequal", "resrev")
T975_DF4 = 2.7764451052


def run_name(arm: str, seed: int) -> str:
    """Choose one run for a seed, matching the treatment's GPU family."""
    if arm in ("width128", "width256", *RESIDUAL_ARMS):
        prefix = "mdu" if seed < 3 else "mdh"
        return f"{prefix}-{arm}-s{seed}-1222"
    if arm == "replay":
        return f"mdh-paths-s{seed}-1222" if seed >= 3 else f"mdu-paths-s{seed}-1221"
    if seed >= 3:
        return f"mdh-{arm}-s{seed}-1221"
    if arm == "local16" and seed < 2:
        return f"mdp-p-local16-s{seed}-1221"
    label = "paths" if arm == "base" else arm
    return f"mdu-{label}-s{seed}-1221"


def measure(folder: Path, arm: str, seed: int, step: int):
    run = run_name(arm, seed)
    data = json.loads((folder / f"{run}-{step}.json").read_text())
    assert data["step"] == step and data["run"] == run
    stats = data["stats"]
    assert not any(stats["drops"])
    experts = [128] * 8 + [512] * 16 if arm == "shift128" else [384] * 24
    assert list(map(len, stats["counts"])) == experts
    widths = [128] * 8 + [320] * 16 if arm == "width128" else [256] * 24
    neurons = np.array(experts) * np.array(widths)
    if arm in ("shift128", "width256", "width128"):
        np.testing.assert_array_equal(stats["neurons"], neurons)
    losses = data["losses"]
    prefix = np.asarray([losses[f"0:{i}"] for i in range(25)])
    assert prefix.shape == (25, 128) and np.isfinite(prefix).all()
    intact = prefix[0]
    delta = (prefix - intact).mean(axis=1)
    out = {
        "intact": intact.mean(),
        "web": intact[:64].mean(),
        "code": intact[64:].mean(),
        "r3": delta[3],
        "r9": delta[9],
        "L0_pct": stats["below03"][0] * 100 / neurons[0],
        "early_pct": sum(stats["below03"][:8]) * 100 / neurons[:8].sum(),
        "late_pct": sum(stats["below03"][8:]) * 100 / neurons[8:].sum(),
        "all_pct": sum(stats["below03"]) * 100 / neurons.sum(),
        "gain0": stats["gain"][0],
    }
    if arm in RESIDUAL_ARMS:
        isolated = np.asarray([losses[f"{i}:{i + 3}"] for i in (0, 3, 6, 9)])
        assert isolated.shape == (4, 128) and np.isfinite(isolated).all()
        out["iso12"] = (isolated - intact).mean()
        out["first12"] = sum(stats["below03"][:12]) * 100 / neurons[:12].sum()
    if arm != "local16":
        for branch in ("shared", "both"):
            out[branch] = (np.asarray(losses[branch + "_0"]) - intact).mean()
    return out, delta


def crossing(curve: np.ndarray) -> str:
    matches = np.flatnonzero(curve >= 0.01)
    return str(matches[0]) if matches.size else "—"


def compare(folder: Path, step: int, control: str):
    baseline = [measure(folder, control, seed, step)[0] for seed in SEEDS]
    treatments = {"width256": ("width128",), "resbase": RESIDUAL_ARMS[1:]}.get(control, ARMS[1:])
    for arm in (control, *treatments):
        rows, curves = zip(*(measure(folder, arm, seed, step) for seed in SEEDS), strict=True)
        print(arm, "N", crossing(np.mean(curves, axis=0)), "by seed", *map(crossing, curves))
        for key in rows[0]:
            absolute = np.array([r[key] for r in rows])
            paired = absolute - np.array([r[key] for r in baseline])
            half = T975_DF4 * paired.std(ddof=1) / np.sqrt(len(paired))
            print(f"{key:<9} {absolute.mean():.6f}   Δ {paired.mean():+.6f} ± {half:.6f}", paired.round(6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--step", type=int, default=5120, choices=(512, 1536, 3072, 5120))
    parser.add_argument(
        "--control",
        choices=("base", "replay", "width256", "resbase"),
        default="base",
        help="Use resbase for residual warmup, width256 for width, replay or base for earlier interventions.",
    )
    args = parser.parse_args()
    compare(args.folder, args.step, args.control)
