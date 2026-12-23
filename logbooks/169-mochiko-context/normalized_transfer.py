# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Transfer progress on direct 4K to 65K 16x growing pilots at fixed recipient origins.

    uv run python -m logbooks.169-mochiko-context.normalized_transfer \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz \
        --recipient d1536 --origin 128

Use --verify 256 512 768 after locking forecasts to reveal named outcomes.
The default donor pool is d768 for d1024 and d768 plus d1024 for larger
recipients. Use --include-d1536 for a second d2048 replay once complete.

Map recipient updates into each smaller run using raw steps, t / 4K steps
(approximately extension tokens per active parameter), or U(t) / U(T).
U sums LR divided by the rung peak from its 4K handoff. T covers the full
scheduled extension through 65K, beyond the pilot endpoint. Invert U on
integer steps, interpolate scores linearly in log updates, and add the mean
donor change to the observed recipient. Near-identical normalized clocks
are expected with the same linear cooldown at each width.

Fraction and exposure share the donors supporting both endpoints under
both mappings. Raw uses that same pool through 768, plus raw_all if the
unrestricted pool differs. No raw forecasts beyond 768. A nearest variant
uses only the largest eligible donor. Local fits use the last three saves.

Pool target bytes within book and code and average the two losses equally.
Errors are forecast minus observation. The joint error is the maximum
absolute error across 4K, full and G4. Negative differences favor the row.
Paired document intervals condition on the training runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, lce_continuation

from .analysis import Estimate, _estimate, matched_draws
from .direct_transfer import ATTENTION, PILOTS, PREFIX, TARGETS
from .dose import extrapolate
from .exposure import _clock
from .horizon import Checkpoint, _chain, _handoff
from .matched_exposure import _interpolate

RUNS = PILOTS | {"d2048": "cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f"}
CHILD = "cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4"
SAVES = {t: float(t) for t in (*PREFIX, 256, 384, 512, 768)}
LATE = (512, 1024, 2048, 3072, 4096)
METRICS = ("4k", "full", "G4")
type Windows = dict[str, tuple[float, float]]


@dataclass(frozen=True)
class Schedule:
    steps_4k: int
    exposure_fraction: np.ndarray


@dataclass(frozen=True)
class Forecast:
    recipient: str
    origin: int
    target: int
    method: str
    donor_updates: Windows
    forecast: dict[str, float]
    actual: dict[str, float] | None
    error: dict[str, Estimate] | None
    max_absolute_error: float | None
    minus_hold_max_error: Estimate | None
    minus_fraction_max_error: Estimate | None


def _schedule(run: Checkpoint, through: int) -> Schedule:
    start = _handoff(run.size, "ctx16k")
    duration = lce_continuation(start, LCE_65K).stop_step - start
    exposure = _clock(run, start, [*range(1, through + 1), duration])
    fraction = np.array([0.0, *(exposure[t] for t in range(1, through + 1))]) / exposure[duration]
    return Schedule(start, fraction)


def _windows(recipient: Schedule, donors: dict[str, Schedule], origin: int, target: int) -> dict[str, Windows]:
    fraction, exposure = {}, {}
    low, high = min(SAVES), max(SAVES)
    for size, donor in donors.items():
        a, b = np.array([origin, target]) * donor.steps_4k / recipient.steps_4k
        u, v = np.interp(
            recipient.exposure_fraction[[origin, target]],
            donor.exposure_fraction,
            np.arange(len(donor.exposure_fraction)),
            left=np.nan,
            right=np.nan,
        )
        if low <= a < b <= high and low <= u < v <= high:
            fraction[size] = float(a), float(b)
            exposure[size] = float(u), float(v)
    if not fraction:
        raise ValueError(f"No donor support for {origin} to {target}")
    windows = {"fraction": fraction, "exposure": exposure}
    if target <= high:
        windows["raw"] = {size: (origin, target) for size in fraction}
    if len(fraction) > 1:
        nearest = next(reversed(fraction))
        windows.update({f"{k}_nearest": {nearest: w[nearest]} for k, w in windows.items()})
    if target <= high and len(fraction) < len(donors):
        windows["raw_all"] = {size: (origin, target) for size in donors}
    return windows


def _paths(root: Path, size: str, steps: list[int]) -> tuple[Checkpoint, list[Path]]:
    paths = [root / f"cg169-p65-{size}-65x16gd4k-u{t}-a.jsonl" for t in steps]
    run = _chain(paths, steps, {CHILD: RUNS["d2048"]})
    expected = CHILD if size == "d2048" and steps[-1] > 2048 else RUNS[size]
    if run.name != expected or run.attention != ATTENTION or run.location[1] != "2026.12.23":
        raise ValueError(f"Unexpected direct growing pilot or attention for {size}")
    return run, paths


def _samples(paths: list[Path], corpus: Path) -> np.ndarray:
    draws = matched_draws(paths, corpus, ("book", "code"))
    short, full = ((draws["book"] + draws["code"]) / 2).transpose(2, 0, 1)
    return np.stack([short, full, short - full], axis=-1)


def _predict(
    steps: list[int], target: int, local: np.ndarray, donors: dict[str, np.ndarray], windows: dict[str, Windows]
) -> dict[str, np.ndarray]:
    hold = local[:, -1]
    values = local.transpose(0, 2, 1).reshape(-1, len(steps))
    fits = extrapolate(steps, target, values)
    predictions = {
        "hold": hold,
        "inverse_root": fits["power-0.5"].reshape(hold.shape),
        "log": fits["log"].reshape(hold.shape),
    }
    for method, support in windows.items():
        changes = [
            _interpolate(SAVES, b, donors[size]) - _interpolate(SAVES, a, donors[size])
            for size, (a, b) in support.items()
        ]
        predictions[method] = hold + np.mean(changes, axis=0)
    return predictions


def _point(values: np.ndarray) -> dict[str, float]:
    return dict(zip(METRICS, values[0].tolist(), strict=True))


def fit(
    root: Path,
    corpus: Path,
    recipient: str,
    origin: int,
    *,
    verify: tuple[int, ...] = (),
    include_d1536: bool = False,
) -> Iterator[Forecast]:
    """Fit fixed-horizon predictions without opening any unrequested recipient endpoints."""
    if origin not in (128, 256) or recipient not in ("d1024", "d1536", "d2048"):
        raise ValueError("Expected a registered recipient and origin")
    if include_d1536 and recipient != "d2048":
        raise ValueError("The additional d1536 donor requires d2048")
    targets = [t for t in (LATE if recipient == "d2048" else TARGETS) if t > origin]
    if not set(verify) <= set(targets):
        raise ValueError("Verification needs a registered target after the origin")
    sizes = ["d768"] if recipient == "d1024" else ["d768", "d1024"]
    if include_d1536:
        sizes.append("d1536")
    steps = [32, 64, 128] if origin == 128 else [64, 128, 256]
    run, paths = _paths(root, recipient, steps)
    schedule = _schedule(run, targets[-1])
    donors = {}
    for size in sizes:
        donor, files = _paths(root, size, list(SAVES))
        donors[size] = _schedule(donor, max(SAVES))
        paths.extend(files)
    data = _samples(paths, corpus)
    local = data[:, : len(steps)]
    by_size = dict(zip(sizes, np.split(data[:, len(steps) :], len(sizes), axis=1), strict=True))

    held = {}
    if verify:
        endpoints = sorted(set(verify))
        _, series = _paths(root, recipient, [*steps, *endpoints])
        # Recreate the same sorted document draws without changing the calibration matrix.
        measurements = _samples(series[len(steps) :], corpus)
        held = dict(zip(endpoints, measurements.swapaxes(0, 1), strict=True))
    for target in targets:
        windows = _windows(schedule, donors, origin, target)
        predictions = _predict(steps, target, local, by_size, windows)
        actual = held.get(target)
        worst = {}
        if actual is not None:
            worst = {name: abs(y - actual).max(axis=1) for name, y in predictions.items()}
        for method, y in predictions.items():
            error = None
            if actual is not None:
                error = {name: _estimate(x) for name, x in zip(METRICS, (y - actual).T, strict=True)}
            yield Forecast(
                recipient=recipient,
                origin=origin,
                target=target,
                method=method,
                donor_updates=windows.get(method, {}),
                forecast=_point(y),
                actual=_point(actual) if actual is not None else None,
                error=error,
                max_absolute_error=float(worst[method][0]) if worst else None,
                minus_hold_max_error=_estimate(worst[method] - worst["hold"]) if worst else None,
                minus_fraction_max_error=_estimate(worst[method] - worst["fraction"]) if worst else None,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", required=True, choices=("d1024", "d1536", "d2048"))
    parser.add_argument("--origin", type=int, required=True, choices=(128, 256))
    parser.add_argument("--include-d1536", action="store_true")
    parser.add_argument("--verify", nargs="+", type=int, default=())
    for row in fit(**vars(parser.parse_args())):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
