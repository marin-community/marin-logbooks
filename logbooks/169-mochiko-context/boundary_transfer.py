# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict the native BPB and gain effects of complete vs reset 262K training histories.

    uv run python -m logbooks.169-mochiko-context.boundary_transfer \
        --panel cross --recipient d1536 --target 64 --mean

The primary forecast averages the smaller widths' full minus cut effects at the
same update. At 128 only d1536 is a donor. For a separate within-width forecast
use --from-64 at 128. Only --verify opens the recipient cut at the target.
--mean adds the registered four-save means alongside raw weights.

Error is prediction minus observed effect. A positive advantage means lower
maximum absolute error across 4K, 64K, full, G4 and G64 than the named reference.
Intervals resample paired documents within each source, conditional on the
training runs. The book_code result weights the two sources equally.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import paired_effects, panel_paths
from .direct_262 import _summary
from .direct_transfer import Panel
from .mean_262 import WINDOWS
from .mean_transfer import Trial
from .repeat_262 import GROUPS

DONORS = {
    ("d1024", 64): ("d768",),
    ("d1536", 64): ("d768", "d1024"),
    ("d2048", 64): ("d768", "d1024", "d1536"),
    ("d2048", 128): ("d1536",),
}


@dataclass(frozen=True)
class Forecast:
    prediction: dict[str, dict[str, Estimate]]
    actual: dict[str, Estimate] | None
    error: dict[str, dict[str, Estimate]]
    max_absolute_error: dict[str, Estimate]
    advantage_over_zero: dict[str, Estimate]
    advantage_over_primary: dict[str, Estimate]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    donors: tuple[Trial, ...]
    mean_windows: dict[str, tuple[int, ...]]
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    outcomes: dict[str, dict[str, Forecast]]


def _forecast(donors: list[dict[str, np.ndarray]], local: dict[str, np.ndarray], method: str) -> Forecast:
    delta = f"{method}_full_minus_cut"
    change = local[f"{method}_full_minus_parent"]
    forecasts = {
        "primary": np.mean([d[delta] for d in donors], axis=0),
        "nearest": donors[-1][delta],
        "local_minus_donor_cut": change - np.mean([d[f"{method}_cut_minus_parent"] for d in donors], axis=0),
        "local": change,
        "zero": np.zeros_like(change),
    }
    actual = local.get(delta)
    errors = {} if actual is None else {k: x - actual for k, x in forecasts.items()}
    # Pair first, then take the maximum over the five metrics within each draw.
    worst = {k: np.max(np.abs(x), axis=1) for k, x in errors.items()}
    return Forecast(
        {k: _summary(x) for k, x in forecasts.items()},
        _summary(actual) if actual is not None else None,
        {k: _summary(x) for k, x in errors.items()},
        {k: _estimate(x) for k, x in worst.items()},
        {k: _estimate(worst["zero"] - x) for k, x in worst.items()},
        {k: _estimate(worst["primary"] - x) for k, x in worst.items()},
    )


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    target: int,
    *,
    mean: bool = False,
    verify: bool = False,
    from_64: bool = False,
) -> Result:
    """Forecast across widths or from the recipient's explicitly selected earlier cut."""
    trial = recipient, target
    if from_64:
        if target != 128 or recipient not in ("d1536", "d2048"):
            raise ValueError("Use --from-64 only at 128 for d1536 or d2048")
        donors = ((recipient, 64),)
    elif trial in DONORS:
        donors = tuple((size, target) for size in DONORS[trial])
    else:
        raise ValueError("Use 64 for d1024, d1536 or d2048, or 128 for d2048")

    token_counts, checkpoints, windows, draws = {}, {}, {}, {}
    for run in (*donors, trial):
        size, step = run
        key = f"{size}@{step}"
        windows[key] = WINDOWS[run] if mean else ()
        checkpoints[key], documents, draws[run] = paired_effects(
            root, panels, size, step, mean=mean, include_cut=run != trial or verify, token_counts=token_counts
        )
    outcomes = {}
    for source, local in draws[trial].items():
        evidence = [draws[d][source] for d in donors]
        outcomes[source] = {
            method: _forecast(evidence, local, method) for method in (("raw", "mean") if mean else ("raw",))
        }
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(recipient, target, donors, windows, checkpoints, hashes, documents, outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=("d1024", "d1536", "d2048"), required=True)
    parser.add_argument("--target", type=int, choices=(64, 128), required=True)
    parser.add_argument("--mean", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--from-64", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        args.target,
        mean=args.mean,
        verify=args.verify,
        from_64=args.from_64,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
