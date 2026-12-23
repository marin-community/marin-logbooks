# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict the signed 65K recipe effect at fixed updates, candidate minus reference.

Example in bash, with the 4x standard and 16x growing pilots at each width:

    uv run python -m logbooks.169-mochiko-context.width_effect \
      --corpus /tmp/m169-eval65-v1.jsonl.gz --target d1536 --update 128 \
      --donor scratch/scores/cg169-p65-d512-65x{4,16g}-u128-a.jsonl \
      --donor scratch/scores/cg169-p65-d768-65x{4,16g}-u128-a.jsonl \
      --donor scratch/scores/cg169-p65-d1024-65x{4,16g}-u128-a.jsonl

After freezing the forecast add --verify REFERENCE CANDIDATE. Each backtest
uses only earlier donors. For active non-embedding counts N, average the
signed projections effect_i * sqrt(N_i / N_target). The exponent is fixed.
The primary book_code measure averages the two within-domain pooled BPBs.
Error is forecast minus actual. Negative absolute-error differences favor
the forecast over carrying the last donor or assuming zero effect.

Intervals resample documents jointly across contexts, runs and widths.
They condition on the runs and scaling form. Check seeds and data overrides
in the launch records. Report a shortened d2048 parent as a separate schedule.
"""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, matched_draws
from .forecast import ACTIVE
from .horizon import _chain, _curves

type Pair = tuple[Path, Path]
SCHEDULE = re.compile(r"-p\d+|-lr\d+(?:p\d+)?")
HARDWARE = re.compile(r"-n\d+cp\d+|-gb200")


@dataclass(frozen=True)
class Prediction:
    domain: str
    metric: str
    update: int
    donors: list[str]
    observed: list[float]
    target: str
    forecast: Estimate
    last: Estimate
    actual: Estimate | None
    error: Estimate | None
    absolute_error_minus_last: Estimate | None
    absolute_error_minus_zero: Estimate | None


def _widths(pairs: list[Pair], update: int) -> list[str]:
    widths = []
    contrasts = set()
    for pair in pairs:
        ref, cand = arms = [_chain([path], [update], {}) for path in pair]
        if ref.size != cand.size or ref.name == cand.name or any(arm.stage != "ctx65k" for arm in arms):
            raise ValueError("Need two distinct 65K pilots per width")
        if SCHEDULE.findall(ref.recipe[1]) != SCHEDULE.findall(cand.recipe[1]):
            raise ValueError("Match parent duration and learning rate within each pair")
        # Hardware changes with width. The shorter d2048 handoff can also
        # have a common LR adjustment relative to the stock donors.
        recipes = []
        for arm in arms:
            weight, variant = arm.recipe
            if arm.size == "d2048":
                variant = SCHEDULE.sub("", variant)
            recipes.append((weight, HARDWARE.sub("", variant), arm.attention))
        contrasts.add(tuple(recipes))
        widths.append(ref.size)
    if len(contrasts) != 1:
        raise ValueError("Recipe or inference settings changed across widths")
    return widths


def fit(corpus: Path, donors: list[Pair], target: str, update: int, *, verify: Pair | None = None) -> list[Prediction]:
    """Backtest each larger donor and forecast the target on the same paired draws."""
    pairs = [*donors, verify] if verify else donors
    sizes = _widths(pairs, update)
    if verify and sizes.pop() != target:
        raise ValueError("Verification files must match target width")
    if not sizes or any(ACTIVE[x] >= ACTIVE[y] for x, y in zip(sizes, [*sizes[1:], target], strict=True)):
        raise ValueError("Supply increasing donor widths strictly below the target")

    paths = [path for arm in zip(*pairs, strict=True) for path in arm]
    samples = matched_draws(paths, corpus, ("book", "code"))
    samples["book_code"] = (samples["book"] + samples["code"]) / 2
    rows = []
    for domain, draws in samples.items():
        for _, reference, metric, values in _curves(draws, ["reference", "candidate"]):
            if reference is None:
                continue
            for i, width in enumerate([*sizes[1:], target], start=1):
                weights = np.sqrt([ACTIVE[s] / ACTIVE[width] for s in sizes[:i]])
                predicted = (values[:, :i] * weights).mean(axis=1)
                last = values[:, i - 1]
                actual = error = vs_last = vs_zero = None
                if i < values.shape[1]:
                    truth = values[:, i]
                    actual = _estimate(truth)
                    error = _estimate(predicted - truth)
                    vs_last = _estimate(abs(predicted - truth) - abs(last - truth))
                    vs_zero = _estimate(abs(predicted - truth) - abs(truth))
                rows.append(
                    Prediction(
                        domain=domain,
                        metric=metric,
                        update=update,
                        donors=sizes[:i],
                        observed=values[0, :i].tolist(),
                        target=width,
                        forecast=_estimate(predicted),
                        last=_estimate(last),
                        actual=actual,
                        error=error,
                        absolute_error_minus_last=vs_last,
                        absolute_error_minus_zero=vs_zero,
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--target", choices=ACTIVE, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument(
        "--donor", dest="donors", action="append", nargs=2, type=Path, required=True, metavar=("REFERENCE", "CANDIDATE")
    )
    parser.add_argument("--verify", nargs=2, type=Path, metavar=("REFERENCE", "CANDIDATE"))
    for row in fit(**vars(parser.parse_args())):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
