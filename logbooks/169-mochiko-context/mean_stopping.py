# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose the earliest direct D2048 262K four-save mean meeting the projected end.

    uv run python -m logbooks.169-mochiko-context.mean_stopping --origin 256

Use the rolling means ending at U/4, U/2 and U on the cross panel. The
primary rule transfers changes at equal budget fractions from all smaller
widths. Each method compares its projected later means and the last observed
mean with its own projected mean ending at update 1833. Require at most .0005
extra BPB at 4K, 16K, 64K and full, and at most .0005 less G64 in each of
books and code. Differences are stop minus end. The book_code average is
descriptive. Token savings charge all training through the selected stop.

Only --verify opens later D2048 cross means and computes a hindsight stop.
Add --fresh to evaluate only the locked choices and endpoint on the second
panel. Repeated selections and fixed-stop pass fractions use paired bootstrap
draws of documents, conditional on the trajectories and overlapping means.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .density_effect import PROJECT_OVERLAP
from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .horizon_262 import Span
from .mean_ladder import MEANS, ORIGINS, Curves, _predict, _read
from .repeat_262 import GROUPS
from .stop_262 import END, RECIPIENT, Forecast, Levels, Verification, _checks, _choice, _verify

METHODS = ("fraction", "log", "relative", "hold", "inverse_root")


@dataclass(frozen=True)
class Result:
    origin: int
    prefix: tuple[int, ...]
    endpoint: int
    tolerance: float
    primary: str
    support: dict[int, dict[str, Span]]
    checkpoints: dict[str, dict[int, str]]
    panels: dict[str, str]
    documents: dict[str, dict[str, int]]
    exclude_overlap: str | None
    forecasts: dict[str, Forecast]
    cross: Verification | None
    fresh: Verification | None


def _actual(draws: dict[str, Curves], steps: tuple[int, ...]) -> Levels:
    return {s: np.stack([rows[RECIPIENT][t] for t in steps], axis=1) for s, rows in draws.items()}


def fit(
    root: Path,
    panels: dict[str, Panel],
    origin: int,
    *,
    verify: bool = False,
    fresh: dict[str, Panel] | None = None,
    exclude_overlap: str | None = None,
) -> Result:
    """Freeze one stop per forecast rule on cross and optionally verify the decisions."""
    if origin not in ORIGINS[RECIPIENT] or panels.keys() != set(GROUPS["cross"]):
        raise ValueError("Use both cross sources and an origin of 256, 512 or 1024")
    if fresh is not None and (not verify or fresh.keys() != set(GROUPS["fresh"])):
        raise ValueError("Use both fresh sources with --verify")

    prefix = (origin // 4, origin // 2, origin)
    steps = tuple(t for t in MEANS[RECIPIENT] if t >= origin)
    donors = {size: grid for size, grid in MEANS.items() if BUDGETS[size] < END}
    later = steps[1:] if verify else ()
    plan = {RECIPIENT: (*prefix, *later), **donors}
    checkpoints, counts, draws = _read(root, panels, plan, exclude_overlap)
    documents = {"cross": counts}
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    # All three donors cover the entire requested fraction range at each
    # permitted D2048 origin. _predict rejects extrapolation in donor time.
    support = {t: {size: (origin * BUDGETS[size] / END, t * BUDGETS[size] / END) for size in donors} for t in steps[1:]}
    predictions: dict[str, Levels] = {method: {} for method in METHODS}
    for source, curves in draws.items():
        history = {t: curves[RECIPIENT][t] for t in prefix}
        smaller = {size: curves[size] for size in donors}
        projected = [_predict(prefix, t, history, smaller, support[t]) for t in steps[1:]]
        for method in METHODS:
            predictions[method][source] = np.stack([history[origin], *(p[method] for p in projected)], axis=1)

    forecasts, selection = {}, {}
    for method, levels in predictions.items():
        reports, selection[method] = _checks(steps, levels)
        forecasts[method] = Forecast(_choice(steps, selection[method]), reports)
    cross = _verify(steps, _actual(draws, steps), forecasts, selection) if verify else None
    independent = None
    if fresh is not None:
        required = tuple(sorted({END, *(f.choice.stop for f in forecasts.values())}))
        identities, counts, values = _read(root, fresh, {RECIPIENT: required}, None)
        if any(identities[RECIPIENT][t] != checkpoints[RECIPIENT][t] for t in required):
            raise ValueError("Different four-save means on cross and fresh")
        documents["fresh"] = counts
        hashes.update({tag: panel.sha256 for tag, panel in fresh.items()})
        independent = _verify(required, _actual(values, required), forecasts, None)
    return Result(
        origin,
        prefix,
        END,
        TOLERANCE,
        METHODS[0],
        support,
        checkpoints,
        hashes,
        documents,
        exclude_overlap,
        forecasts,
        cross,
        independent,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--origin", type=int, choices=ORIGINS[RECIPIENT], required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    if args.fresh and not args.verify:
        parser.error("--fresh requires --verify")
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.origin,
        verify=args.verify,
        fresh=panel_paths(args.corpus_dir, "fresh") if args.fresh else None,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
