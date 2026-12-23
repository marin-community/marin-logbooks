# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Test absolute cumulative-rate transfer at 262K, anchored at d2048 update 32.

    uv run python -m logbooks.169-mochiko-context.matched_exposure --corpus PANEL \
        project --series U8 U16 U32 --donor D32 D64 D128 D256 D512 --target 64
    uv run python -m logbooks.169-mochiko-context.matched_exposure --corpus PANEL \
        contrast --default U64 --quarter U256 --parent BASE
    uv run python -m logbooks.169-mochiko-context.matched_exposure --corpus PANEL \
        probe --equal-steps U32 --equal-dose U128 --verify FAST32

Supply D754 too for default-rate U128. Append --verify ENDPOINT to score a
locked forecast. Use --include-16k before the subcommand on panels with all
four histories.

Transfer the d1536 growing pilot's change interpolated in log cumulative
LR / rung peak, with fixed inherited attention on d2048. The pilots differ
in attention and in handoff. The within-d2048 contrast compares near-equal
exposure at different token counts. Errors are prediction minus observation.
At d1024, probe uses direct measurements from the regular-rate run to
predict the same steps at 4x rate, or the same approximate dose. Use U254
for FAST64 as the regular-rate run ends two updates before U256.
Intervals resample paired documents, conditional on these training runs.
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .analysis import _estimate, attention_settings, matched_draws
from .exposure import _clock, _weight
from .horizon import Checkpoint, _chain, _checkpoint, _handoff
from .train import D2048_65K_NAME, D2048_65K_STEP, D2048_65K_VERSION

DONOR = "cg169-d1536-262k-x16-754-growing-8b776e41"
DONOR_STEPS = [32, 64, 128, 256, 512, 754]
PREFIX = [8, 16, 32]
DEFAULT = "cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e"
CONTINUATION = "cg169-d2048-262k-x16-128-s224884-inherit-gb200-from32-74b57db0"
QUARTER = "cg169-d2048-262k-x16-256-s224884-inherit-lr0p25-gb200-b135d21a"
REGULAR = "cg169-d1024-262k-x16-254-growing-a6a97892"
FAST = "cg169-d1024-262k-x16-64-growing-lr4-fb20a7f7"
GROWING = ("ctx262k", 1.66, 65536, 0.20, 1.0, 0.0, 0.0, None)
INHERITED = ("ctx262k", 1.48, 16384, 0.20, 1.0, 0.0, 0.0, None)


def _check_pilot(run: Checkpoint, *names: str) -> None:
    attention = GROWING if run.name in (DONOR, REGULAR, FAST) else INHERITED
    if run.name not in names or run.location[1] != D2048_65K_VERSION or run.attention != attention:
        raise ValueError(f"Expected one of {names} with its registered attention and version, got {run}")


def _samples(paths: list[Path], corpus: Path, source: str, include_16k: bool) -> dict[str, np.ndarray]:
    # matched_draws sorts by document and uses the same resampling seed for every history.
    samples = {}
    for cap in (("4k", "16k", "64k") if include_16k else ("4k", "64k")):
        short, full = matched_draws(paths, corpus, [source], cap)[source].transpose(2, 0, 1)
        if "full" in samples and not np.array_equal(samples["full"], full):
            raise ValueError("Expected the same complete documents at every history")
        samples[cap] = short
        samples["full"] = full
        if cap != "16k":
            samples[f"G{cap[:-1]}"] = short - full
    return samples


def _interpolate(clock: dict[int, float], at: float, values: np.ndarray) -> np.ndarray:
    grid = list(clock.values())
    if not grid[0] <= at <= grid[-1]:
        raise ValueError(f"Exposure {at} outside donor support [{grid[0]}, {grid[-1]}]. Include D754 for default U128")
    i = max(1, int(np.searchsorted(grid, at)))
    fraction = math.log(at / grid[i - 1]) / math.log(grid[i] / grid[i - 1])
    return values[:, i - 1] + fraction * (values[:, i] - values[:, i - 1])


def _summary(values: np.ndarray) -> dict[str, float]:
    return asdict(_estimate(values))


def project(
    corpus: Path,
    *,
    series: list[Path],
    donor: list[Path],
    target: int,
    verify: Path | None = None,
    source: str = "book",
    include_16k: bool = False,
) -> dict:
    """Freeze predictions using the named recipient through 32 and the completed donor only."""
    run = _chain(series, PREFIX, {})
    _check_pilot(run, DEFAULT, QUARTER)
    if target not in (64, 128, 256) or len(donor) not in (5, 6):
        raise ValueError("Use a target of 64, 128 or 256 and donor steps 32/64/128/256/512[/754]")
    steps = DONOR_STEPS[: len(donor)]
    small = _chain(donor, steps, {})
    _check_pilot(small, DONOR)
    u = _clock(run, D2048_65K_STEP, [*PREFIX, target])
    d = _clock(small, _handoff(small.size, small.stage), steps)
    data = _samples(series + donor, corpus, source, include_16k)
    predictions = {}
    for metric, values in data.items():
        first, last, historical = values[:, 0], values[:, 2], values[:, 3:]
        predictions[metric] = {
            "exposure": last + (_interpolate(d, u[target], historical) - _interpolate(d, u[32], historical)),
            "steps": last + (historical[:, steps.index(target)] - historical[:, 0]),
            "local_rate": last + (last - first) * _weight(u[8], u[32], u[target]),
            "hold": last,
        }
    result = dict(
        pilot=run.name,
        lr_multiplier=1.0 if run.name == DEFAULT else 0.25,
        target=target,
        source=source,
        donor=DONOR,
        exposure=u,
        donor_exposure=d,
        observed={m: dict(zip(PREFIX, values[0, :3].tolist(), strict=True)) for m, values in data.items()},
        forecast={m: {k: _summary(v) for k, v in estimates.items()} for m, estimates in predictions.items()},
    )
    if verify is not None:
        end = _chain([*series, verify], [*PREFIX, target], {CONTINUATION: DEFAULT})
        actual = _samples([verify], corpus, source, include_16k)
        errors = {m: {k: v - actual[m][:, 0] for k, v in estimates.items()} for m, estimates in predictions.items()}
        worst = {k: np.maximum.reduce([abs(e[k]) for e in errors.values()]) for k in errors["full"]}
        result.update(
            endpoint=end.name,
            actual={m: _summary(v[:, 0]) for m, v in actual.items()},
            error={m: {k: _summary(v) for k, v in estimates.items()} for m, estimates in errors.items()},
            max_absolute_error={k: _summary(v) for k, v in worst.items()},
            exposure_minus_other_max_error={
                k: _summary(worst["exposure"] - v) for k, v in worst.items() if k != "exposure"
            },
        )
    return result


def contrast(
    corpus: Path,
    *,
    default: Path,
    quarter: Path,
    parent: Path | None = None,
    source: str = "book",
    include_16k: bool = False,
) -> dict:
    """Measure default minus quarter rate on paired documents at a 1:4 update ratio."""
    high, low = _checkpoint(default), _checkpoint(quarter)
    _check_pilot(high, DEFAULT, CONTINUATION)
    _check_pilot(low, QUARTER)
    if low.update != 4 * high.update:
        raise ValueError("Expected registered default and quarter rates with inherited attention at t and 4t")
    paths = [default, quarter]
    if parent is not None:
        with parent.open() as stream:
            row = json.loads(next(stream))
        suffix = f"/{D2048_65K_NAME}/{D2048_65K_VERSION}/checkpoints/step-{D2048_65K_STEP}"
        if row["size"] != "d2048" or not row["checkpoint"].endswith(suffix) or attention_settings(row) != INHERITED:
            raise ValueError("Expected the staged 65K parent with identical inherited 262K attention")
        paths.append(parent)
    values = _samples(paths, corpus, source, include_16k)
    result = dict(source=source, default_minus_quarter={m: _summary(v[:, 0] - v[:, 1]) for m, v in values.items()})
    for i, (key, run) in enumerate((("default", high), ("quarter", low))):
        clock = _clock(run, D2048_65K_STEP, [run.update])
        result[key] = dict(
            pilot=run.name,
            exposure=clock,
            actual={m: _summary(v[:, i]) for m, v in values.items()},
            minus_parent={m: _summary(v[:, i] - v[:, 2]) for m, v in values.items()} if parent else None,
        )
    return result


def probe(
    corpus: Path,
    *,
    equal_steps: Path,
    equal_dose: Path,
    verify: Path | None = None,
    source: str = "book",
    include_16k: bool = False,
) -> dict:
    """Test two fixed forecasts of the faster d1024 pilot, sharing the same document draws."""
    start, later = _checkpoint(equal_steps), _checkpoint(equal_dose)
    _check_pilot(start, REGULAR)
    _check_pilot(later, REGULAR)
    if start.update not in (4, 8, 16, 32, 64) or later.update != min(4 * start.update, start.end):
        raise ValueError("Expected paired times t and min(4t, 254) from the d1024 trajectory")
    paths = [equal_steps, equal_dose]
    if verify is not None:
        _check_pilot(_chain([verify], [start.update], {}), FAST)
        paths.append(verify)
    data = _samples(paths, corpus, source, include_16k)
    result = dict(target=start.update, donor_update=later.update, source=source)
    for name, index in (("steps", 0), ("dose", 1)):
        result[name] = {m: _summary(v[:, index]) for m, v in data.items()}
    if verify is not None:
        result["actual"] = {m: _summary(v[:, 2]) for m, v in data.items()}
        error = {m: v[:, :2] - v[:, 2:] for m, v in data.items()}
        worst = np.maximum.reduce([abs(v) for v in error.values()])
        for name, index in (("steps", 0), ("dose", 1)):
            result[f"{name}_error"] = {m: _summary(v[:, index]) for m, v in error.items()}
            result[f"{name}_max_error"] = _summary(worst[:, index])
        result["dose_minus_steps_max_error"] = _summary(worst[:, 1] - worst[:, 0])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--source", choices=("book", "code"), default="book")
    parser.add_argument("--include-16k", action="store_true")
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("project")
    fit.add_argument("--series", required=True, type=Path, nargs=3)
    fit.add_argument("--donor", required=True, type=Path, nargs="+")
    fit.add_argument("--target", required=True, type=int, choices=(64, 128, 256))
    fit.add_argument("--verify", type=Path)
    compare = modes.add_parser("contrast")
    compare.add_argument("--default", required=True, type=Path)
    compare.add_argument("--quarter", required=True, type=Path)
    compare.add_argument("--parent", type=Path)
    fast = modes.add_parser("probe")
    fast.add_argument("--equal-steps", type=Path, required=True)
    fast.add_argument("--equal-dose", type=Path, required=True)
    fast.add_argument("--verify", type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    fn = {"project": project, "contrast": contrast, "probe": probe}[mode]
    print(json.dumps(fn(**args), allow_nan=False))


if __name__ == "__main__":
    main()
