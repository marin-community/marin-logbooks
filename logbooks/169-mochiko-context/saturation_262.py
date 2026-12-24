# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Test inverse-root saturation of G64 on the direct 262K trajectory.

    uv run python -m logbooks.169-mochiko-context.saturation_262 \
        --recipient d2048 --origin 128

Only --verify U [U ...] reads later recipient outcomes. D1024 and D1536 are
retrospective checks. The prospective test is D2048 from 32/64/128 to
256, 512, 1024 and 1833. Every comparison uses the same raw checkpoints.

The modeling assumption is a shared long-run pooled G64 S, estimated as the
mean of smaller widths' final gains. For the recipient fit G(t) = S + A/sqrt(t)
by matching the average of its three geometric prefix observations. Use the
signed difference, allowing predicted gain to decline when the prefix exceeds
S. Keep the observed book-code offset by applying the pooled gain change to
each source. Hold 4K, 16K and 64K losses at their prefix means and derive
full BPB by subtraction. Doubling uses the shared donor G64 slope instead.
Common applies slopes at every cap. Hold copies the last save.

Resample documents jointly across widths, arms and saves, conditional on runs.
Pool by target bytes within source and weight sources equally. The scorecard
reports absolute errors on G64, full BPB and the worst of all five metrics.
Average weights each verified target equally within each draw. Negative
minus_doubling favors saturation over constant gain per doubling.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import panel_paths
from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .doubling_262 import FIRST_DONOR_STEP, Forecast, Verification, _slope, _verify
from .horizon_262 import GRID, METRICS, ORIGINS, _read, _summary
from .repeat_262 import GROUPS, PANELS

ORIGIN_STEPS = (32, 128)
GAIN = METRICS.index("G64")
FULL = METRICS.index("full")
SHORT = METRICS.index("64k")
type Observations = dict[tuple[str, int], np.ndarray]


@dataclass(frozen=True)
class Errors:
    g64: Estimate
    full: Estimate
    worst: Estimate


@dataclass(frozen=True)
class Scorecard:
    absolute: dict[str, Errors]
    minus_hold: Errors
    minus_doubling: Errors
    minus_common: Errors


@dataclass(frozen=True)
class Result:
    recipient: str
    origin: int
    prospective: bool
    prefix: tuple[int, ...]
    donor_steps: dict[str, tuple[int, ...]]
    exclude_overlap: str | None
    terminal_g64: dict[str, Estimate]
    asymptote: Estimate
    forecast: dict[str, Forecast]
    verification: dict[str, dict[int, Verification]]
    scorecard: dict[str, dict[str, Scorecard]]


def _compare(errors: dict[str, np.ndarray]) -> Scorecard:
    def summarize(matrix: np.ndarray) -> Errors:
        return Errors(*(_estimate(x) for x in matrix.T))

    def versus(key: str) -> Errors:
        return summarize(errors["primary"] - errors[key])

    return Scorecard(
        {key: summarize(matrix) for key, matrix in errors.items()},
        versus("hold"),
        versus("doubling"),
        versus("common"),
    )


def _project(
    values: Observations,
    recipient: str,
    prefix: tuple[int, ...],
    donor_steps: dict[str, tuple[int, ...]],
    increments: dict[int, np.ndarray],
) -> tuple[Forecast, dict[int, Verification], dict[str, Scorecard]]:
    slopes = {d: _slope({t: values[d, t] for t in steps}, steps) for d, steps in donor_steps.items()}
    shared = np.mean(list(slopes.values()), axis=0)
    mean = np.stack([values[recipient, t] for t in prefix], axis=-1).mean(axis=-1)
    targets, verification, cards = {}, {}, {}
    errors = {}
    for target, increment in increments.items():
        common = mean + np.log2(target / prefix[1]) * shared
        doubling, primary = mean.copy(), mean.copy()
        doubling[:, FULL] = mean[:, SHORT] - common[:, GAIN]
        primary[:, FULL] = mean[:, SHORT] - (mean[:, GAIN] + increment)
        levels = {"primary": primary, "hold": values[recipient, prefix[-1]], "doubling": doubling, "common": common}
        predictions = {k: np.column_stack((x[:, :GAIN], x[:, SHORT] - x[:, FULL])) for k, x in levels.items()}
        targets[target] = {k: _summary(v) for k, v in predictions.items()}
        if (recipient, target) in values:
            actual = values[recipient, target]
            verification[target] = _verify(predictions, actual)
            errors[target] = {}
            for method, x in predictions.items():
                loss = abs(x - actual)
                errors[target][method] = np.column_stack((loss[:, GAIN], loss[:, FULL], loss.max(axis=1)))
            cards[str(target)] = _compare(errors[target])
    if errors:
        # Targets along one trajectory share the same resampled titles and projects.
        cards["average"] = _compare(
            {k: np.mean([e[k] for e in errors.values()], axis=0) for k in next(iter(errors.values()))}
        )
    return Forecast({d: _summary(s) for d, s in slopes.items()}, _summary(shared), targets), verification, cards


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    origin: int,
    verify: tuple[int, ...] = (),
    *,
    exclude_overlap: str | None = None,
) -> Result:
    """Forecast every later raw save from a three-save prefix and strictly smaller donors."""
    if panels.keys() != set(GROUPS["cross"]) or recipient not in ORIGINS or origin not in ORIGIN_STEPS:
        raise ValueError("Use both cross panels and a registered recipient with origin 32 or 128")
    targets = tuple(t for t in GRID[recipient] if t > origin)
    if len(set(verify)) != len(verify) or not set(verify) <= set(targets):
        raise ValueError("Verify only distinct later saves")
    prefix = (origin // 4, origin // 2, origin)
    donor_steps = {
        d: tuple(t for t in grid if t >= FIRST_DONOR_STEP) for d, grid in GRID.items() if BUDGETS[d] < BUDGETS[recipient]
    }
    keys = [(recipient, t) for t in prefix] + [(d, t) for d, steps in donor_steps.items() for t in steps]
    held = [(recipient, t) for t in verify]
    draws = {
        PANELS[tag][0]: _read(root, tag, panel, keys, held, exclude_overlap=exclude_overlap)
        for tag, panel in panels.items()
    }
    draws["book_code"] = (draws["book"] + draws["code"]) / 2
    levels = {source: dict(zip(keys + held, x, strict=True)) for source, x in draws.items()}
    pooled = levels["book_code"]
    terminals = {d: pooled[d, steps[-1]][:, GAIN] for d, steps in donor_steps.items()}
    limit = np.mean(list(terminals.values()), axis=0)
    observed = np.mean([pooled[recipient, t][:, GAIN] for t in prefix], axis=0)
    # Solve mean(G(t)) = S + A * mean(t^(-1/2)) for A, separately on each draw.
    scale = np.mean(np.power(prefix, -0.5))
    increments = {t: (limit - observed) * (1 - t**-0.5 / scale) for t in targets}

    forecast, verification, scorecard = {}, {}, {}
    for source, values in levels.items():
        forecast[source], verification[source], scorecard[source] = _project(
            values, recipient, prefix, donor_steps, increments
        )
    return Result(
        recipient,
        origin,
        recipient == "d2048" and origin == 128,
        prefix,
        donor_steps,
        exclude_overlap,
        {d: _estimate(x) for d, x in terminals.items()},
        _estimate(limit),
        forecast,
        verification,
        scorecard,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=ORIGINS, required=True)
    parser.add_argument("--origin", type=int, choices=ORIGIN_STEPS, required=True)
    parser.add_argument("--verify", type=int, nargs="+", default=())
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.recipient,
        args.origin,
        tuple(args.verify),
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
