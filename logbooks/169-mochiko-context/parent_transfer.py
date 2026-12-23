# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Transfer the change from a native 16K parent to update 512 of each staged 65K recipe.

    uv run python -m logbooks.169-mochiko-context.parent_transfer \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz

By default, use d768, d1024 and d1536 to predict d2048 with no recipient
65K pilot. Use --recipient d1536 for the two-donor check. --last-anchor 128
adds matched-trajectory forecasts through that update. --verify separately
reveals the four recipient endpoints after fitting.

The parent vector is (4K BPB, 16K BPB, difference). The 65K endpoint vector
uses the full prompt in place of 16K. Pool bytes within books and code and
average domains equally. The d2048 parent is the shortened 16K 4x run.
Growing recipes at d1536 use CP4 and standard uses CP1.

Joint error averages each recipe's maximum absolute error over the three
metrics. Negative MAE differences favor the row over its named reference.
Intervals resample documents jointly across recipes, checkpoints and widths,
conditional on the observed training runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, attention_settings, matched_draws
from .budget_scorecard import ARMS, EARLY
from .direct_transfer import ATTENTION, DOMAINS
from .forecast_bands import paired_curves
from .horizon import _checkpoint
from .native import stage_model_and_checkpoint
from .triple_forecast import RESUMES, RUNS, SIZES

ANCHORS = (*EARLY, 128, 256)
METRICS = ("4k", "full", "G4")
PARTIAL = "/grug/cg169-d2048-16k-x4-2048-gb200-486cb765/2026.12.23/checkpoints/step-222836"


@dataclass(frozen=True)
class Comparison:
    mae: Estimate
    minus_parent_mean: Estimate
    minus_parent_hold: Estimate
    minus_log_width: Estimate


@dataclass(frozen=True)
class Report:
    recipient: str
    donors: tuple[str, ...]
    method: str
    forecast: dict[str, dict[str, float]]
    actual: dict[str, dict[str, float]] | None
    max_error_by_arm: dict[str, float] | None
    errors: dict[str, Comparison] | None


def _parent_path(root: Path, size: str) -> Path:
    if size == "d2048":
        path = root / "cg169-l65-d2048-16x4-u2048-a0-a.jsonl"
        suffix = PARTIAL
    else:
        path = root / f"cg169-e65-{size}-16-a.jsonl"
        _, checkpoint = stage_model_and_checkpoint(size, "ctx16k")
        suffix = "/grug/" + checkpoint.rsplit("/grug/", 1)[1]
    with path.open() as rows:
        row = json.loads(next(rows))
    if (
        row["size"] != size
        or not row["checkpoint"].endswith(suffix)
        or attention_settings(row) != attention_settings({"stage": "ctx16k"})
    ):
        raise ValueError(f"Expected the native 16K parent for {size}")
    return path


def _pooled(paths: list[Path], corpus: Path, cap: str) -> np.ndarray:
    draws = matched_draws(paths, corpus, DOMAINS, cap)
    return (draws["book"] + draws["code"]) / 2


def _parents(root: Path, corpus: Path, sizes: tuple[str, ...]) -> dict[str, np.ndarray]:
    paths = [_parent_path(root, size) for size in sizes]
    # Every matched_draws call uses the same sorted IDs and source-specific seed.
    four = _pooled(paths, corpus, "4k")
    mid = _pooled(paths, corpus, "16k")
    if not np.array_equal(four[..., 1], mid[..., 1]):
        raise ValueError("Unpaired 4K and 16K views")
    short, long = four[..., 0], mid[..., 0]
    values = np.stack((short, long, short - long), axis=-1)
    return {size: values[:, i : i + 1] for i, size in enumerate(sizes)}


def _endpoint(root: Path, corpus: Path, size: str) -> np.ndarray:
    paths = []
    for arm in ARMS:
        path = root / f"cg169-p65-{size}-65x{arm}-u512-a.jsonl"
        run = _checkpoint(path)
        pilot = RUNS[size, arm]
        expected = ATTENTION if arm.endswith("g") else attention_settings({"stage": "ctx65k"})
        if run.update != 512 or run.attention != expected or (run.name != pilot and RESUMES.get(run.name) != pilot):
            raise ValueError(f"Unexpected 512-update endpoint for {size} {arm}")
        paths.append(path)
    short, full = _pooled(paths, corpus, "4k").transpose(2, 0, 1)
    return np.stack([short, full, short - full], axis=-1)


def fit(root: Path, corpus: Path, recipient: str, last_anchor: int = 0) -> dict[str, np.ndarray]:
    """Return paired predictions by draw, recipe and metric, reading only permitted prefixes."""
    if recipient not in SIZES[-2:] or last_anchor not in (0, *ANCHORS):
        raise ValueError("Use a registered recipient and a pilot anchor before 512")
    donors = SIZES[: SIZES.index(recipient)]
    parent = _parents(root, corpus, (*donors, recipient))
    limits = dict.fromkeys(donors, 512)
    if last_anchor:
        limits[recipient] = last_anchor
    curves = paired_curves(root, corpus, limits, ARMS, pilot_ids=RUNS)
    endpoints = np.stack([curves[s][512] for s in donors])
    changes = endpoints - np.stack([parent[s] for s in donors])
    base = parent[recipient]

    # OLS with an intercept on log hidden width, including the two-donor line.
    x = np.log([int(size[1:]) for size in (*donors, recipient)])
    dx = x[:-1] - x[:-1].mean()
    weights = 1 / len(donors) + dx * (x[-1] - x[:-1].mean()) / (dx @ dx)
    predictions = {
        "parent_mean": base + changes.mean(axis=0),
        "parent_nearest": base + changes[-1],
        "parent_hold": np.broadcast_to(base, endpoints[-1].shape),
        "log_width": np.tensordot(weights, endpoints, axes=1),
        "absolute_nearest": endpoints[-1],
    }
    for step in ANCHORS:
        if step <= last_anchor:
            increments = endpoints - np.stack([curves[s][step] for s in donors])
            predictions[f"pilot_{step}"] = curves[recipient][step] + increments.mean(axis=0)
    return predictions


def _point(values: np.ndarray) -> dict[str, dict[str, float]]:
    return {arm: dict(zip(METRICS, y.tolist(), strict=True)) for arm, y in zip(ARMS, values[0], strict=True)}


def evaluate(
    root: Path, corpus: Path, recipient: str = "d2048", last_anchor: int = 0, *, verify: bool = False
) -> list[Report]:
    """Score frozen forecasts against the held endpoint only on explicit verification."""
    predictions = fit(root, corpus, recipient, last_anchor)
    actual = _endpoint(root, corpus, recipient) if verify else None
    errors, worst = {}, {}
    if actual is not None:
        for method, y in predictions.items():
            absolute = abs(y - actual)
            worst[method] = absolute.max(axis=-1)
            errors[method] = np.column_stack([absolute.mean(axis=1), worst[method].mean(axis=1)])

    reports = []
    for method, y in predictions.items():
        scores = maxima = None
        if actual is not None:
            maxima = dict(zip(ARMS, worst[method][0].tolist(), strict=True))
            scores = {
                name: Comparison(
                    _estimate(e),
                    _estimate(e - errors["parent_mean"][:, i]),
                    _estimate(e - errors["parent_hold"][:, i]),
                    _estimate(e - errors["log_width"][:, i]),
                )
                for i, (name, e) in enumerate(zip((*METRICS, "joint"), errors[method].T, strict=True))
            }
        reports.append(
            Report(
                recipient,
                SIZES[: SIZES.index(recipient)],
                method,
                _point(y),
                _point(actual) if actual is not None else None,
                maxima,
                scores,
            )
        )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", choices=SIZES[-2:], default=SIZES[-1])
    parser.add_argument("--last-anchor", type=int, choices=(0, *ANCHORS), default=0)
    parser.add_argument("--verify", action="store_true")
    for row in evaluate(**vars(parser.parse_args())):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
