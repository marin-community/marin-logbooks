# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare per-prompt Newton calibration to the fixed corrected two-view policy.

Fit each cap independently before scoring. The 4K control is the corrected
short predictor. Every longer cap uses the existing causal mixture of its
own prediction and that short predictor. G4 and G16 subtract full BPB from
their respective controls. Deltas subtract the fixed prior policy. Paired
95% intervals resample documents and pool bytes within each source.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_match, _estimate
from .conditional_ensemble import BLEND_ARMS, _interval, _panel, _samples, _token_losses
from .conditional_report import TEMPERATURE
from .newton_scores import FEATURES, RIDGES, _policy, _read
from .policy_comparison import _identity


@dataclass(frozen=True)
class Parameters:
    documents: int
    calibrated: int
    mean: list[float]
    std: list[float]
    clipped_fraction: list[float]


@dataclass(frozen=True)
class Result:
    source: str
    coefficient: float
    ridge: int
    fixed_full: Estimate
    full: Estimate
    g4: Estimate
    g16: Estimate | None
    delta_4k: Estimate
    delta_16k: Estimate | None
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_g4: Estimate
    delta_g16: Estimate | None
    parameters: dict[str, Parameters]
    feature_order: tuple[str, ...] = FEATURES


def _summary(params, source, cap, column) -> Parameters:
    domains = {"book", "code"} if source == "book_code" else {source}
    values = [(theta[column], used) for (s, _, c), (theta, used) in params.items() if s in domains and c == cap]
    array = np.stack([theta for theta, _ in values])
    return Parameters(
        documents=len(values),
        calibrated=sum(used for _, used in values),
        mean=array.mean(axis=0).tolist(),
        std=array.std(axis=0).tolist(),
        clipped_fraction=((array == 0) | (array == 0.5)).mean(axis=0).tolist(),
    )


def compare(
    scores: Path, corpus: Path, coefficient: float, *, per_source: int = 0, reference: Path | None = None
) -> list[Result]:
    """Report paired changes, optionally requiring exact parity with a separate fixed run."""
    base, sources, caps = _panel(scores, corpus, per_source)
    native, fixed, fitted, params = _read(scores, base, coefficient)
    if reference:
        original, _, _ = _panel(reference, corpus, per_source)
        _check_match(base, original)
        if _identity(scores) != _identity(reference):
            raise ValueError("Reference model differs from Newton model")
        previous, old = _token_losses(reference, original, guard=0, temperature=TEMPERATURE)
        arm = BLEND_ARMS[coefficient]
        for key in native:
            if not np.array_equal(native[key], previous[key]) or not np.array_equal(fixed[key], old[arm][key]):
                raise ValueError(f"Native or fixed token losses differ from the reference for {key}")
    policies = [_policy(base, losses) for losses in (fixed, *fitted.values())]
    samples = _samples(base, sources, caps, policies)
    results = []
    for source, sample in samples.items():
        full = sample["full"]
        g4 = sample["4k"] - full
        g16 = sample["16k"] - full if "16k" in caps else None
        delta = {cap: values - values[:, :1] for cap, values in sample.items()}
        for i, ridge in enumerate(RIDGES, 1):
            results.append(
                Result(
                    source=source,
                    coefficient=coefficient,
                    ridge=ridge,
                    fixed_full=_estimate(full[:, 0]),
                    full=_estimate(full[:, i]),
                    g4=_estimate(g4[:, i]),
                    g16=_estimate(g16[:, i]) if g16 is not None else None,
                    delta_4k=_estimate(delta["4k"][:, i]),
                    delta_16k=_estimate(delta["16k"][:, i]) if "16k" in caps else None,
                    delta_32k=_estimate(delta["32k"][:, i]) if "32k" in caps else None,
                    delta_full=_estimate(delta["full"][:, i]),
                    delta_g4=_estimate(g4[:, i] - g4[:, 0]),
                    delta_g16=_estimate(g16[:, i] - g16[:, 0]) if g16 is not None else None,
                    parameters={cap: _summary(params, source, cap, i - 1) for cap in (*caps, "full")},
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Optional exact conditional_bias --token-losses parity check.")
    parser.add_argument("--coefficient", type=float, required=True, choices=tuple(BLEND_ARMS))
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    rows = compare(args.scores, args.corpus, args.coefficient, per_source=args.per_source, reference=args.reference)
    if args.compact:
        print("source ridge | Δ4K | Δ16K | Δ32K | Δfull | ΔG4 | ΔG16 | full mean θ (global +/-, conditional +/-)")
    for row in rows:
        if args.compact:
            values = row.delta_4k, row.delta_16k, row.delta_32k, row.delta_full, row.delta_g4, row.delta_g16
            means = " ".join(f"{x:.4f}" for x in row.parameters["full"].mean)
            print(f"{row.source} {row.ridge}", *map(_interval, values), means, sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
