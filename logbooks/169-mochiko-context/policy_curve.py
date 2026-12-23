# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast 65K context gain and the effect of frozen inference policies.

    uv run python -m logbooks.169-mochiko-context.policy_curve \
        --corpus PANEL --coefficient 0.125 --series U128 U256 U512 U1024 \
        --updates 128 256 512 1024 --target 2048 --resume CHILD_ID PARENT_ID

Add --verify U2048 only after freezing predictions. Inputs are conditional_bias
token losses with guard 0 and scale 16. Average byte-pooled book and code BPB
equally. Each contrast subtracts native at the same update. A shrinking benefit
has negative slope for G4/G16 and positive slope for BPB. Slopes fit an intercept
and log2(updates) over calibration points. Intervals resample the same documents
across checkpoints and policies, conditional on one trajectory.

Errors are forecast minus observed. For combined G4, compare a direct log fit
to native log plus the latest measured combined-minus-native gain. A negative
log_absolute_error_minus_held favors forecasting the change in correction.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, Estimate, _check_corpus, _check_match, _estimate, read_scores
from .conditional_ensemble import _interval
from .dose import extrapolate
from .horizon import _chain
from .policy_comparison import BLEND, POLICIES, _identity, _policies, _samples
from .residual_report import CAPS

METRICS = ("bpb_4k", "bpb_16k", "bpb_32k", "bpb_full", "g4", "g16")
HELD = "native_log_plus_last_correction"


@dataclass(frozen=True)
class Curve:
    size: str
    coefficient: float
    policy: str
    reference: str | None
    metric: str
    observed: dict[int, Estimate]
    slope_per_doubling: Estimate
    target: int
    forecasts: dict[str, Estimate]
    actual: Estimate | None
    actual_minus_last: Estimate | None
    errors: dict[str, Estimate] | None
    log_absolute_error_minus_held: Estimate | None


def _panel(paths: list[Path], corpus: Path, coefficient: float) -> np.ndarray:
    """Return paired draws indexed by resample, update, policy and metric."""
    base = None
    samples = []
    for path in paths:
        _identity(path)
        scores = read_scores(path)
        if base is None:
            sources = {row.source for row in scores.values()}
            if not {"book", "code"} <= sources <= set(NATURAL):
                raise ValueError("Expected both book and code on a natural panel")
            _check_corpus(corpus, scores, CAPS, sorted(sources), 0)
            base = scores
        else:
            _check_match(base, scores)
            if any(row.n_tokens != scores[key].n_tokens for key, row in base.items()):
                raise ValueError("Different target token counts")
        variants = _policies(path, scores, coefficient)
        # _samples sorts UIDs and uses fixed per-domain seeds across calls.
        samples.append((_samples("book", variants)[1] + _samples("code", variants)[1]) / 2)
    return np.stack(samples, axis=1)


def fit(
    series: list[Path],
    corpus: Path,
    updates: list[int],
    target: int,
    coefficient: float,
    *,
    verify: Path | None = None,
    parents: dict[str, str] | None = None,
) -> list[Curve]:
    """Fit each policy level and its paired effect without fitting to the optional endpoint."""
    if len(series) != len(updates) or len(updates) < 3 or updates[0] <= 0 or min(np.diff([*updates, target])) <= 0:
        raise ValueError("Supply at least three increasing positive updates below target and one score per update")
    if coefficient not in BLEND:
        raise ValueError("Choose coefficient 0.125 or 0.25")
    paths = [*series, verify] if verify else series
    chain = _chain(paths, [*updates, target] if verify else updates, parents or {})
    samples = _panel(paths, corpus, coefficient)
    x = np.log2(updates)
    dx = x - x.mean()
    slopes = dx / (dx @ dx)
    n = len(updates)
    results = []
    for j, metric in enumerate(METRICS):
        native = samples[:, :, 0, j]
        for i, policy in enumerate(POLICIES):
            values = samples[:, :, i, j]
            for reference in (None, "native") if i else (None,):
                data = values - native if reference else values
                observed = data[:, :n]
                fits = extrapolate(updates, target, observed)
                if metric == "g4" and policy == "both" and reference is None:
                    native_log = extrapolate(updates, target, native[:, :n])["log"]
                    fits[HELD] = native_log + (observed[:, -1] - native[:, n - 1])
                actual = change = errors = contrast = None
                if verify:
                    outcome = data[:, n]
                    actual = _estimate(outcome)
                    change = _estimate(outcome - fits["last"])
                    errors = {name: _estimate(prediction - outcome) for name, prediction in fits.items()}
                    if HELD in fits:
                        contrast = _estimate(abs(fits["log"] - outcome) - abs(fits[HELD] - outcome))
                results.append(
                    Curve(
                        size=chain.size,
                        coefficient=coefficient,
                        policy=policy,
                        reference=reference,
                        metric=metric,
                        observed={step: _estimate(observed[:, k]) for k, step in enumerate(updates)},
                        slope_per_doubling=_estimate(observed @ slopes),
                        target=target,
                        forecasts={name: _estimate(prediction) for name, prediction in fits.items()},
                        actual=actual,
                        actual_minus_last=change,
                        errors=errors,
                        log_absolute_error_minus_held=contrast,
                    )
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--series", type=Path, nargs="+", required=True)
    parser.add_argument("--updates", type=int, nargs="+", required=True)
    parser.add_argument("--target", type=int, default=2048)
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND), required=True)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--resume", nargs=2, action="append", default=[], metavar=("CHILD_ID", "PARENT_ID"))
    parser.add_argument("--compact", action="store_true")
    args = vars(parser.parse_args())
    resume = args.pop("resume")
    if len(dict(resume)) != len(resume):
        parser.error("Duplicate continuation ID")
    compact = args.pop("compact")
    rows = fit(**args, parents=dict(resume))
    if compact:
        print("policy metric | observed | slope/doubling | last | log | inverse root | native log + held | actual | ΔAE")
    for row in rows:
        if compact:
            name = f"{row.policy} - native" if row.reference else row.policy
            points = " ".join(f"{t}={x.value:.6f}" for t, x in row.observed.items())
            predictions = [row.forecasts.get(k) for k in ("last", "log", "power-0.5", HELD)]
            values = [row.slope_per_doubling, *predictions, row.actual, row.log_absolute_error_minus_held]
            print(f"{name} {row.metric}", points, *map(_interval, values), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
