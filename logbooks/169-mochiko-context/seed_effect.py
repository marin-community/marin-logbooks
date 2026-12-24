# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict the average of two new paired shuffles at a previously measured width.

    uv run python -m logbooks.169-mochiko-context.seed_effect \
        --panel cross --recipient d1536

The effect is full-history minus 65K-cut training at 64 direct 262K updates.
Positive G64 and negative losses favor full history. The primary outcome is
the four-save mean's book_code G64. Raw endpoints are secondary. All four
widths supply their original seed. Predict with the recipient's own effect,
the equal mean of the other three effects, or halfway between these.

Only --verify opens repeats, by default at the recipient alone. In this mode
width_minus_others subtracts the frozen original peer mean. To test whether
an excess persists against contemporaneous peers, add --paired-widths. This
pairs every seed across widths and leaves the three forecasts fixed.

Errors are prediction minus repeat mean. Sign agreement compares those two
points. both_retain_sign requires both repeat points to retain the original
nonzero direction. Seed SD is descriptive across three paired effects. All
95% intervals resample documents conditional on the runs. Pool bytes within
book and code, then weight the two equally.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_boundary import CUT_PILOTS
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_transfer import Panel
from .horizon_262 import METRICS, _summary
from .paired_control import Trajectory
from .periodic_effect import METHODS, SOURCES, Levels, _read
from .pool_effect import Metrics, Scores
from .repeat_262 import GROUPS, PANELS
from .repeat_pilots import ORIGINAL_SEED, REPEAT_SEEDS, repeat_pilot
from .train import DIRECT_65K, PILOT_WINDOW

SEEDS = (ORIGINAL_SEED, *REPEAT_SEEDS)


@dataclass(frozen=True)
class Variation:
    by_seed: dict[int, Metrics]
    mean: Metrics
    seed_sd: dict[str, float]
    repeat_mean: Metrics
    repeat_minus_original: Metrics
    both_retain_sign: dict[str, bool]


@dataclass(frozen=True)
class Forecast:
    prediction: dict[str, Metrics]
    error: dict[str, Metrics]
    sign_agreement: dict[str, dict[str, bool]]
    g64_absolute_error: dict[str, Estimate]
    max_absolute_error: dict[str, Estimate]
    effect: Variation | None
    width_minus_others: Variation | None


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    others: tuple[str, ...]
    original_seed: int
    repeat_seeds: tuple[int, ...]
    mean_window: tuple[int, ...]
    excess_reference: str
    checkpoints: dict[str, dict[int, dict[str, str]]]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, dict[str, Forecast]]


def _variation(samples: np.ndarray) -> Variation:
    # Axes are seed, paired document draw (point first), metric.
    points = samples[:, 0]
    repeats = samples[1:].mean(axis=0)
    retained = (points[1:] * points[0] > 0).all(axis=0)
    return Variation(
        by_seed={seed: _summary(x) for seed, x in zip(SEEDS, samples, strict=True)},
        mean=_summary(samples.mean(axis=0)),
        seed_sd=dict(zip(METRICS, points.std(axis=0, ddof=1).tolist(), strict=True)),
        repeat_mean=_summary(repeats),
        repeat_minus_original=_summary(repeats - samples[0]),
        both_retain_sign=dict(zip(METRICS, retained.tolist(), strict=True)),
    )


def _forecast(local: np.ndarray, others: np.ndarray) -> Forecast:
    prediction = {"own": local[0], "others": others[0], "shrink": (local[0] + others[0]) / 2}
    errors, signs = {}, {}
    effect = excess = None
    if len(local) > 1:
        effect = _variation(local)
        # With recipient-only verification, broadcast the original peer draw across all three seeds.
        excess = _variation(local - others)
        actual = local[1:].mean(axis=0)
        for name, values in prediction.items():
            errors[name] = values - actual
            agree = np.sign(values[0]) == np.sign(actual[0])
            signs[name] = dict(zip(METRICS, agree.tolist(), strict=True))
    return Forecast(
        prediction={name: _summary(x) for name, x in prediction.items()},
        error={name: _summary(x) for name, x in errors.items()},
        sign_agreement=signs,
        g64_absolute_error={name: _estimate(abs(x[:, METRICS.index("G64")])) for name, x in errors.items()},
        max_absolute_error={name: _estimate(abs(x).max(axis=1)) for name, x in errors.items()},
        effect=effect,
        width_minus_others=excess,
    )


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    paired_widths: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Pair both training arms and all selected seeds on the same document draws."""
    if recipient not in CUT_PILOTS or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Select a registered width and a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    if paired_widths and not verify:
        raise ValueError("--paired-widths requires --verify")

    others = tuple(size for size in CUT_PILOTS if size != recipient)
    reference: dict[str, Scores] = {}
    checkpoints: dict[str, dict[int, dict[str, str]]] = {}
    effects: dict[str, list[Levels]] = {}
    selected = SEEDS if verify else (ORIGINAL_SEED,)
    for seed in selected:
        suffix = "" if seed == ORIGINAL_SEED else f"s{seed}"
        widths = (recipient, *others) if seed == ORIGINAL_SEED or paired_widths else (recipient,)
        for size in widths:
            steps = tuple(DIRECT_65K[size][1] + t for t in PILOT_WINDOW)
            ids = checkpoints.setdefault(size, {}).setdefault(seed, {})
            arms = {}
            for arm, label in (("full", "dir"), ("cut", "chunk")):
                run = Trajectory(arm, f"262x16{label}{suffix}", repeat_pilot(size, seed, arm), steps)
                arms[arm] = _read(root, panels, size, run, reference, ids, exclude_overlap)
            effects.setdefault(size, []).append({m: arms["full"][m] - arms["cut"][m] for m in METHODS})

    outcomes: dict[str, dict[str, Forecast]] = {source: {} for source in SOURCES}
    for method in METHODS:
        draws = {size: np.stack([e[method] for e in samples]) for size, samples in effects.items()}
        peers = np.mean([draws[size] for size in others], axis=0)
        for i, source in enumerate(SOURCES):
            outcomes[source][method] = _forecast(draws[recipient][:, i], peers[:, i])

    documents = {PANELS[tag][0]: sum(r.condition == "full" for r in rows.values()) for tag, rows in reference.items()}
    documents["code"] -= int(exclude_overlap is not None)
    return Result(
        recipient,
        PILOT_WINDOW[-1],
        others,
        ORIGINAL_SEED,
        REPEAT_SEEDS,
        PILOT_WINDOW,
        "same_seed" if paired_widths else "original",
        checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        exclude_overlap,
        outcomes,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=CUT_PILOTS, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--paired-widths", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        verify=args.verify,
        paired_widths=args.paired_widths,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
