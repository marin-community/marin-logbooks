# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the effect of 8x versus 16x sampling across paired 65K training shuffles.

    uv run python -m logbooks.169-mochiko-context.shuffle_transfer \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d1536 --origin 128 --target 512

Freeze before adding --verify. Each donor contributes equally at equal fractions
of 4K training, interpolating in log updates. The delta prediction transfers
the donor's 8x minus 16x effect directly. With --origin, native predictions add
donor changes to each recipient seed's own starting levels. Both native rows
use the choice implied by their joint prediction. Zero assumes zero effect
for delta and no change from origin for each native series.

The primary domain is book_code. Intervals resample paired documents conditional
on the runs. Compare the maximum absolute error across 4K, full and G4 after
averaging over all seeds, and the mean of per-seed maxima for 65537 and 65538.
Negative differences from zero favor the forecast.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import odds_transfer as odds
from .analysis import Estimate, _estimate
from .direct_transfer import DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .long_transfer import DEVELOPMENT_HASH
from .matched_exposure import _interpolate
from .shuffle_variation import SEEDS, TARGETS, WEIGHTS, _choice, draws

RECIPIENTS = ("d1024", "d1536")
type Draws = dict[tuple[str, str, int], np.ndarray]


@dataclass(frozen=True)
class Summary:
    by_seed: dict[int, dict[str, Estimate]]
    mean: dict[str, Estimate]
    choice_by_seed: dict[int, int]
    choice_on_mean: int


@dataclass(frozen=True)
class Error:
    max_error_of_mean: Estimate
    new_seed_mean_max_error: Estimate
    max_error_of_mean_minus_zero: Estimate
    new_seed_mean_max_error_minus_zero: Estimate


@dataclass(frozen=True)
class Result:
    panel: str
    domain: str
    recipient: str
    target: int
    origin: int | None
    donor_targets: dict[str, float]
    donor_origins: dict[str, float]
    method: str
    output: str
    prediction: Summary
    observed: Summary | None
    error: Error | None


def _at(data: Draws, panel: str, domain: str, size: str, at: float) -> np.ndarray:
    steps = odds._bracket(size, at)
    if len(steps) == 1:
        return data[panel, domain, steps[0]]
    values = np.stack([data[panel, domain, t] for t in steps], axis=1)
    return _interpolate({t: float(t) for t in steps}, at, values)


def _methods(values: np.ndarray) -> dict[str, np.ndarray]:
    # Keep the recipient seed axis even when all seeds receive one common prediction.
    others = [values[:, np.arange(len(SEEDS)) != i].mean(axis=1) for i in range(len(SEEDS))]
    return {
        "pool": np.broadcast_to(values.mean(axis=1, keepdims=True), values.shape),
        "original": np.broadcast_to(values[:, :1], values.shape),
        "same_seed": values,
        "other_seeds": np.stack(others, axis=1),
        "zero": np.zeros_like(values),
    }


def _summary(values: np.ndarray, delta: np.ndarray) -> Summary:
    return Summary(
        {seed: odds._estimates(values[:, i]) for i, seed in enumerate(SEEDS)},
        odds._estimates(values.mean(axis=1)),
        dict(zip(SEEDS, _choice(delta[0]).tolist(), strict=True)),
        int(_choice(delta[0].mean(axis=0, keepdims=True))[0]),
    )


def _error(prediction: np.ndarray, actual: np.ndarray, zero: np.ndarray) -> Error:
    def losses(y):
        diff = y - actual
        return abs(diff.mean(axis=1)).max(axis=-1), abs(diff[:, 1:]).max(axis=-1).mean(axis=1)

    pooled, new = losses(prediction)
    pooled_zero, new_zero = losses(zero)
    return Error(_estimate(pooled), _estimate(new), _estimate(pooled - pooled_zero), _estimate(new - new_zero))


def fit(
    root: Path,
    development: Panel,
    books: Panel,
    code: Panel,
    recipient: str,
    *,
    target: int,
    origin: int | None = None,
    verify: bool = False,
) -> Iterator[Result]:
    """Transfer donor contrasts and optional changes, reading the recipient target only for verification."""
    if recipient not in RECIPIENTS or target not in TARGETS[recipient]:
        raise ValueError("Use a registered d1024 or d1536 target")
    if origin is not None and (origin not in TARGETS[recipient] or origin >= target):
        raise ValueError("Use a registered origin strictly earlier than target")
    targets = odds._support(recipient, target).get("fraction", {})
    origins = {}
    if origin is not None:
        start = odds._support(recipient, origin).get("fraction", {})
        targets = {s: t for s, t in targets.items() if s in start}
        origins = {s: start[s] for s in targets}
    if not targets:
        raise ValueError("No common donor support at equal fractions of 4K training")

    donors = {}
    for size, end in targets.items():
        steps = set(odds._bracket(size, end))
        if size in origins:
            steps.update(odds._bracket(size, origins[size]))
        donors[size] = draws(root, development, books, code, size, targets=tuple(sorted(steps)))
    observed_steps = [origin] if origin is not None else []
    if verify:
        observed_steps.append(target)
    # draws defaults an empty set to every registered step, so skip it entirely when blind.
    recipient_data = {}
    if observed_steps:
        recipient_data = draws(root, development, books, code, recipient, targets=tuple(observed_steps))

    for panel in ("development", "fresh"):
        for domain in ("book_code", *DOMAINS):
            ends = np.stack([_at(donors[s], panel, domain, s, at) for s, at in targets.items()])
            forecasts = {"delta": _methods((ends[:, :, :, 1] - ends[:, :, :, 0]).mean(axis=0))}
            if origin is not None:
                starts = np.stack([_at(donors[s], panel, domain, s, at) for s, at in origins.items()])
                changes = _methods((ends - starts).mean(axis=0))
                anchor = recipient_data[panel, domain, origin]
                for i, w in enumerate(WEIGHTS):
                    forecasts[f"native_{w}"] = {m: anchor[:, :, i] + y[:, :, i] for m, y in changes.items()}

            actual = {}
            if verify:
                measured = recipient_data[panel, domain, target]
                actual = {f"native_{w}": measured[:, :, i] for i, w in enumerate(WEIGHTS)}
                actual["delta"] = actual["native_8"] - actual["native_16"]
            for output, predictions in forecasts.items():
                observed = _summary(actual[output], actual["delta"]) if verify else None
                for method, prediction in predictions.items():
                    choice_delta = prediction
                    if output != "delta":
                        choice_delta = forecasts["native_8"][method] - forecasts["native_16"][method]
                    yield Result(
                        panel,
                        domain,
                        recipient,
                        target,
                        origin,
                        targets,
                        origins,
                        method,
                        output,
                        _summary(prediction, choice_delta),
                        observed,
                        _error(prediction, actual[output], predictions["zero"]) if verify else None,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", required=True, choices=RECIPIENTS)
    parser.add_argument("--target", required=True, type=int)
    parser.add_argument("--origin", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        target=args.target,
        origin=args.origin,
        verify=args.verify,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
