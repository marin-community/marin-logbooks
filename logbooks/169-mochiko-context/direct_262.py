# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast 262K extension at matched optimizer age on the 24 long books.

    uv run python -m logbooks.169-mochiko-context.direct_262 \
        --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz \
        --recipient direct-long --origin 128

The direct-long forecast covers updates 256, 512, 1024 and 1833.
Its only d2048 inputs are the direct 65K parent with --origin 0 or the
32/64/128 direct saves with --origin 128. The original d2048 comparison
through 128 includes the staged reference. Use --recipient staged --origin
128 for the staged continuation. Only --verify opens recipient target scores.
Errors are prediction minus measurement. Paired intervals resample titles.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, attention_settings
from .dose import extrapolate
from .horizon import _checkpoint
from .matched_exposure import CONTINUATION, DEFAULT, INHERITED, _interpolate, _samples
from .train import D2048_65K_NAME, D2048_65K_STEP, D2048_65K_VERSION, DIRECT_65K

METRICS = ("4k", "64k", "full", "G4", "G64")
BUDGETS = {"d768": 95, "d1024": 254, "d1536": 754, "d2048": 1833}
SAVES = {
    "d768": (1, 2, 4, 8, 16, 32, 64, 95),
    "d1024": (2, 4, 8, 16, 32, 64, 128, 254),
    "d1536": (4, 8, 16, 32, 64, 128, 256, 512, 754),
    "d2048": (8, 16, 32, 64, 128),
}
PILOTS = {
    "d768": "cg169-d768-262k-x16-95-direct65-inherit-f5196a23",
    "d1024": "cg169-d1024-262k-x16-254-direct65-inherit-fc00ac45",
    "d1536": "cg169-d1536-262k-x16-754-direct65-inherit-18aeecf6",
    "d2048": "cg169-d2048-262k-x16-128-direct65-inherit-gb200-c0005085",
}
STAGED_END = "cg169-d2048-262k-x16-1833-s224884-inherit-gb200-from128-466a1f2e"
DIRECT_END = "cg169-d2048-262k-x16-1833-direct65-inherit-gb200-from128-04f6569a"
LONG_TARGETS = (256, 512, 1024, 1833)
# First entry is the prespecified pilot. For the two continuations it
# serves only as an origin. The earlier d2048 grid already covers 128.
GRID = {
    "d1024": (8, 16, 32, 254),
    "d1536": (16, 32, 64, 754),
    "d2048": (32, 64, 128),
    "staged": (128, *LONG_TARGETS),
    "direct-long": (128, *LONG_TARGETS),
}
type Curve = dict[int, np.ndarray]


@dataclass(frozen=True)
class Projection:
    recipient: str
    origin: int
    target: int
    method: str
    donors: dict[str, tuple[float, float]]
    forecast: dict[str, Estimate]
    actual: dict[str, Estimate] | None
    error: dict[str, Estimate] | None
    max_error: Estimate | None
    minus_hold: Estimate | None
    minus_blend: Estimate | None


def _size(arm: str) -> str:
    return "d2048" if arm in ("staged", "direct-long") else arm


def _path(root: Path, arm: str, step: int) -> Path:
    size = _size(arm)
    key = "ih" if arm == "staged" else "dir"
    label = f"262x16{key}-u{step}" if step else f"65{key}"
    path = root / f"cg169-b262-{size}-{label}-a.jsonl"
    if step:
        run = _checkpoint(path)
        if arm == "staged":
            expected = STAGED_END if step > 128 else CONTINUATION if step > 32 else DEFAULT
        elif size == "d2048" and step > 128:
            expected = DIRECT_END
        else:
            expected = PILOTS[size]
        if (run.name, run.update, run.attention, run.location[1]) != (expected, step, INHERITED, D2048_65K_VERSION):
            raise ValueError(f"Unexpected 262K pilot at {path}")
        return path
    with path.open() as stream:
        row = json.loads(next(stream))
    name, start = (D2048_65K_NAME, D2048_65K_STEP) if arm == "staged" else DIRECT_65K[size]
    suffix = f"/{name}/{D2048_65K_VERSION}/checkpoints/step-{start}"
    if row["size"] != size or not row["checkpoint"].endswith(suffix) or attention_settings(row) != INHERITED:
        raise ValueError(f"Unexpected 65K parent at {path}")
    return path


def _read(root: Path, corpus: Path, plan: dict[str, tuple[int, ...]]) -> dict[str, Curve]:
    keys = [(arm, u) for arm, steps in plan.items() for u in steps]
    paths = [_path(root, arm, u) for arm, u in keys]
    draws = _samples(paths, corpus, "book", False)
    values = np.stack([draws[m] for m in METRICS], axis=-1)
    curves = {arm: {} for arm in plan}
    for i, (arm, u) in enumerate(keys):
        curves[arm][u] = values[:, i]
    return curves


def _at(curve: Curve, step: float) -> np.ndarray:
    if step in curve:
        return curve[int(step)]
    clock = {u: float(u) for u in sorted(curve) if u}
    if not clock or not min(clock) <= step <= max(clock):
        raise ValueError(f"Outside observed positive updates at {step}")
    return _interpolate(clock, step, np.stack([curve[t] for t in clock], axis=1))


def _summary(values: np.ndarray) -> dict[str, Estimate]:
    return {key: _estimate(v) for key, v in zip(METRICS, values.T, strict=True)}


def fit(root: Path, corpus: Path, recipient: str, origin: int, verify: tuple[int, ...] = ()) -> Iterator[Projection]:
    """Fit without reading recipient outcomes and optionally score frozen forecasts."""
    pilot, *later = GRID[recipient]
    if origin not in (0, pilot) or (recipient == "staged" and origin != pilot):
        raise ValueError("Use the registered origin")
    targets = later if origin or recipient == "direct-long" else [pilot, *later]
    if not set(verify) <= set(targets):
        raise ValueError("Verify only registered later observations")
    size = _size(recipient)
    prefix = (origin // 4, origin // 2, origin) if origin else (0,)
    plan = {recipient: prefix}
    donors = [d for d in SAVES if BUDGETS[d] < BUDGETS[size]]
    for d in donors:
        # Raw-step contrasts can require later observations than the fraction fit.
        plan[d] = tuple(t for t in ((0,) if not origin else ()) + SAVES[d] if t <= max(targets))
    if recipient == "d2048":
        plan["staged"] = (origin, *targets)
    curves = _read(root, corpus, plan)
    # Keep every bootstrap matrix unchanged during verification. The shared
    # origin observation checks the outcome files against the original inputs.
    truth = _read(root, corpus, {recipient: (origin, *verify)})[recipient] if verify else {}
    local = curves[recipient]
    hold = local[origin]
    for target in targets:
        spans = {d: (origin * BUDGETS[d] / BUDGETS[size], target * BUDGETS[d] / BUDGETS[size]) for d in donors}
        changes = [_at(curves[d], b) - _at(curves[d], a) for d, (a, b) in spans.items()]
        forecast = {"hold": hold, "fraction": hold + np.mean(changes, axis=0), "nearest": hold + changes[-1]}
        support = {"fraction": spans, "nearest": {donors[-1]: spans[donors[-1]]}}
        equal = [d for d in donors if target <= max(curves[d])]
        if equal:
            forecast["steps"] = hold + np.mean([_at(curves[d], target) - _at(curves[d], origin) for d in equal], axis=0)
            support["steps"] = {d: (origin, target) for d in equal}
        if recipient == "d2048":
            forecast["staged"] = hold + (curves["staged"][target] - curves["staged"][origin])
            support["staged"] = {"staged": (origin, target)}
        if origin:
            y = np.stack([local[t] for t in prefix], axis=-1)
            fits = extrapolate(list(prefix), target, y.reshape(-1, len(prefix)))
            forecast["log"] = fits["log"].reshape(hold.shape)
            forecast["inverse_root"] = fits["power-0.5"].reshape(hold.shape)
            forecast["blend"] = (forecast["inverse_root"] + forecast["fraction"]) / 2
            support["blend"] = spans
        actual = truth.get(target)
        worst = {} if actual is None else {k: abs(p - actual).max(axis=1) for k, p in forecast.items()}
        for method, p in forecast.items():
            yield Projection(
                recipient,
                origin,
                target,
                method,
                support.get(method, {}),
                _summary(p),
                _summary(actual) if actual is not None else None,
                _summary(p - actual) if actual is not None else None,
                _estimate(worst[method]) if worst else None,
                _estimate(worst[method] - worst["hold"]) if worst else None,
                _estimate(worst[method] - worst["blend"]) if "blend" in worst else None,
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", choices=GRID, required=True)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--verify", type=int, nargs="+", default=())
    args = parser.parse_args()
    for row in fit(args.root, args.corpus, args.recipient, args.origin, tuple(args.verify)):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
