# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose a stop on the 79 development documents and carry it unchanged to the 238.

    uv run python -m logbooks.169-mochiko-context.long_stop \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d1536 --endpoint 2048

Use 1536, 2048 or 2560 for d1536 and 6144 for d2048. Freeze first, then
append --verify to score all recipient saves from origin through endpoint.
Each method compares with its own projected endpoint. Deltas are stop
minus endpoint. Allow at most .0005 higher 4K and full BPB and .0005
less G4. Hold forecasts no change, so it always stops at the origin.

Token ratio counts all recipient extension updates through the stop.
The observed earliest passing save on each panel is a hindsight diagnostic.
Paired document intervals and joint pass fractions keep the original
development choice and training runs fixed.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import SIGNS, TOLERANCE, _gaps, _select
from .direct_transfer import DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .long_transfer import DEVELOPMENT_HASH, PREFIX, TARGETS, _read, fit
from .normalized_transfer import METRICS

ENDPOINTS = {"d1536": (1536, 2048, 2560), "d2048": (6144,)}


@dataclass(frozen=True)
class Verification:
    earliest: int
    delta: dict[str, Estimate]
    passed: bool
    pass_fraction: float


@dataclass(frozen=True)
class Decision:
    recipient: str
    origin: int
    endpoint: int
    method: str
    panel: str
    stop: int
    token_ratio: float
    forecast_delta: dict[str, float]
    observed: Verification | None


def _observations(
    root: Path, development: Panel, books: Panel, code: Panel, size: str, grid: tuple[int, ...]
) -> dict[str, np.ndarray]:
    # The d2048 origin is a continuation. Include its original segment to verify lineage.
    plan = {size: (PREFIX[size][0], *grid) if size == "d2048" else grid}
    panels = {
        "development": _read(root, development, "p65", DOMAINS, plan),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), plan),
            **_read(root, code, "project65", ("code",), plan),
        },
    }
    return {
        panel: np.stack([(curves["book"][size, t] + curves["code"][size, t]) / 2 for t in grid], axis=1)
        for panel, curves in panels.items()
    }


def evaluate(
    root: Path, development: Panel, books: Panel, code: Panel, recipient: str, endpoint: int, *, verify: bool = False
) -> Iterator[Decision]:
    """Select on development forecasts, then optionally check the fixed stops on both panels."""
    if endpoint not in ENDPOINTS[recipient]:
        raise ValueError(f"Expected endpoint in {ENDPOINTS[recipient]} for {recipient}")
    origin = PREFIX[recipient][-1]
    grid = (origin, *(t for t in TARGETS[recipient] if t <= endpoint))
    forecasts = defaultdict(dict)
    for row in fit(root, development, books, code, recipient, extended_d1024=endpoint == 2560):
        if row.domain == "book_code" and row.target <= endpoint:
            forecasts[row.method][row.panel, row.target] = [row.forecast[m] for m in METRICS]

    # All methods start at the measured origin, supplied by hold at the first horizon.
    choices = {}
    for method, points in forecasts.items():
        for panel in ("development", "fresh"):
            points[panel, origin] = forecasts["hold"][panel, grid[1]]
        values = np.array([points["development", t] for t in grid])
        choices[method] = int(_select(_gaps(values), TOLERANCE))

    measured = _observations(root, development, books, code, recipient, grid) if verify else {}
    for method, i in choices.items():
        for panel in ("development", "fresh"):
            stop = grid[i]
            points = forecasts[method]
            delta = np.subtract(points[panel, stop], points[panel, endpoint])
            observed = None
            if verify:
                values = measured[panel]
                actual = values[:, i] - values[:, -1]
                passes = (actual * SIGNS <= TOLERANCE).all(axis=1)
                observed = Verification(
                    earliest=grid[int(_select(_gaps(values[0]), TOLERANCE))],
                    delta={m: _estimate(y) for m, y in zip(METRICS, actual.T, strict=True)},
                    passed=bool(passes[0]),
                    pass_fraction=float(passes[1:].mean()),
                )
            yield Decision(
                recipient,
                origin,
                endpoint,
                method,
                panel,
                stop,
                endpoint / stop,
                dict(zip(METRICS, delta.tolist(), strict=True)),
                observed,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", choices=ENDPOINTS, required=True)
    parser.add_argument("--endpoint", type=int, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for row in evaluate(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        args.endpoint,
        verify=args.verify,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
