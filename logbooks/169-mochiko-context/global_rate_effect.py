# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast changing only global Q/K/V/O learning rates in 64 direct 262K updates.

    uv run python -m logbooks.169-mochiko-context.global_rate_effect \
        --panel cross --exclude-overlap --recipient d2048

The scaled multiplier rounds sqrt(A_768 / A_D) to three decimals, with A
the sum of scheduled MuonH rates over 64 updates. Fixed uses 1.5. For each
smaller width and each arm divide its paired change from regular by log
multiplier. Primary averages these slopes equally and multiplies by the
recipient log ratio for each comparison. Copy averages the same contrast
at smaller widths. Zero is available even without donors (--no-transfer).
Only --verify reads recipient treatments. Errors subtract observations.

The primary decision uses scaled minus regular at the uniform four-save
weight mean. Require full BPB down at least .0005, higher G64 and at most
.0005 increased loss at 4K, 16K and 64K in both domains. Direction accepts
any strict full improvement with the same gain and short checks. Use that
check against fixed to distinguish scaling from a common multiplier.
Intervals resample paired documents conditional on these training runs.
Pool bytes within domains and weight book and code equally in book_code.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _joint
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .horizon_262 import _summary
from .paired_control import Trajectory
from .periodic_effect import DOMAINS, METHODS, SOURCES, TARGET, Levels, _read
from .pool_effect import Metrics
from .repeat_262 import GROUPS, PANELS
from .temporal_mean import GLOBAL_PILOTS, PILOT_WINDOW
from .train import DIRECT_65K

SCALED = {"d1024": 1.235, "d1536": 1.601, "d2048": 1.962}
ARMS = ("scaled", "fixed")
COMPARISONS = (("scaled", "regular"), ("fixed", "regular"), ("scaled", "fixed"))


@dataclass(frozen=True)
class Decision:
    strict: Joint
    direction: Joint


@dataclass(frozen=True)
class Forecast:
    prediction: dict[str, Metrics]
    actual: Metrics | None
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    advantage_over_controls: dict[str, Estimate]
    joint: dict[str, Decision]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    mean_window: tuple[int, ...]
    donors: tuple[str, ...]
    multipliers: dict[str, dict[str, float]]
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, dict[str, dict[str, Forecast]]]
    both_sources: dict[str, dict[str, dict[str, Decision]]]


def _decision(delta: np.ndarray) -> Decision:
    # Axes are domain, paired draw, metric. Joint draws require every domain.
    good = (delta[..., :3] <= TOLERANCE).all(axis=-1) & (delta[..., 4] > 0)
    strict = (good & (delta[..., 3] <= -TOLERANCE)).all(axis=0)
    direction = (good & (delta[..., 3] < 0)).all(axis=0)
    return Decision(_joint(strict), _joint(direction))


def _report(values: Levels, i: int) -> Forecast:
    predicted = {k: v[i] for k, v in values.items() if k != "actual"}
    actual = values["actual"][i] if "actual" in values else None
    errors = {} if actual is None else {k: x - actual for k, x in predicted.items()}
    worst = {k: abs(x).max(axis=-1) for k, x in errors.items()}
    return Forecast(
        prediction={k: _summary(x) for k, x in predicted.items()},
        actual=_summary(actual) if actual is not None else None,
        error={k: _summary(x) for k, x in errors.items()},
        max_absolute_error={k: _estimate(x) for k, x in worst.items()},
        advantage_over_controls={
            k: _estimate(x - worst["primary"]) for k, x in worst.items() if "primary" in worst and k != "primary"
        },
        joint={k: _decision(v[i : i + 1]) for k, v in values.items()},
    )


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    transfer: bool = True,
    exclude_overlap: str | None = None,
) -> Result:
    """Predict all three paired rate contrasts and optionally verify both recipient arms."""
    if not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Select a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    donors = tuple(s for s in SCALED if transfer and int(s[1:]) < int(recipient[1:]))
    multipliers = {s: {"regular": 1.0, "scaled": SCALED[s], "fixed": 1.5} for s in (*donors, recipient)}
    reference, checkpoints = {}, {}
    levels: dict[str, dict[str, Levels]] = {}
    for size in multipliers:
        steps = tuple(DIRECT_65K[size][1] + t for t in PILOT_WINDOW)
        runs = [Trajectory("regular", "262x16dir", PILOTS[size], steps)]
        if size != recipient or verify:
            runs.extend(Trajectory(arm, f"262x16g{arm}", GLOBAL_PILOTS[size, arm], steps) for arm in ARMS)
        checkpoints[size] = {}
        levels[size] = {method: {} for method in METHODS}
        for run in runs:
            draws = _read(root, panels, size, run, reference, checkpoints[size], exclude_overlap)
            for method in METHODS:
                levels[size][method][run.arm] = draws[method]

    outcomes = {source: {method: {} for method in METHODS} for source in SOURCES}
    both = {method: {} for method in METHODS}
    for method in METHODS:
        data = {size: group[method] for size, group in levels.items()}
        local = data[recipient]
        slopes = [(data[s][arm] - data[s]["regular"]) / math.log(multipliers[s][arm]) for s in donors for arm in ARMS]
        for arm, control in COMPARISONS:
            key = f"{arm}_minus_{control}"
            values = {"zero": np.zeros_like(local["regular"])}
            if donors:
                ratio = multipliers[recipient][arm] / multipliers[recipient][control]
                values["primary"] = np.mean(slopes, axis=0) * math.log(ratio)
                values["copy"] = np.mean([data[s][arm] - data[s][control] for s in donors], axis=0)
            if verify:
                values["actual"] = local[arm] - local[control]
            both[method][key] = {k: _decision(x[: len(DOMAINS)]) for k, x in values.items()}
            for i, source in enumerate(SOURCES):
                outcomes[source][method][key] = _report(values, i)

    documents = {PANELS[tag][0]: sum(r.condition == "full" for r in rows.values()) for tag, rows in reference.items()}
    documents["code"] -= int(exclude_overlap is not None)
    return Result(
        recipient,
        TARGET,
        PILOT_WINDOW,
        donors,
        multipliers,
        checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        exclude_overlap,
        outcomes,
        both,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=SCALED, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--no-transfer", action="store_true", help="Skip all smaller-width scores.")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        verify=args.verify,
        transfer=not args.no_transfer,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
