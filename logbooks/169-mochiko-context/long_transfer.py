# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict later direct 4K to 65K progress on development and fresh panels.

    uv run python -m logbooks.169-mochiko-context.long_transfer \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d1536

The primary blend averages the local inverse-root fit on the last three
saves and the mean smaller-run increment. Interpolate donor scores in log
updates at the same fractions of 4K steps. Rate fits inverse square root
of cumulative LR at 256/768 or 2048/4096. Freeze before passing --verify.
Use --origin to move the forecast to a later registered save. It advances
the local three-point window and the donor start while retaining the
initial rate anchor. Only --verify opens later recipient saves.

For d1536, --extended-d1024 adds donor saves 896 and 1024 and enables
targets 2304 and 2560. D2048 uses all three extended ledgers and reports
the mean and blend without d1536 as controls. Conditional scores supply
only native loss. Pool target bytes per source and average sources equally.
Errors are forecast minus observation. Negative joint differences favor
the reported method. Intervals resample documents, conditional on the runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _check_match, _draws, _estimate, _select
from .direct_transfer import ATTENTION, DOMAINS, Curve, Panel
from .dose import extrapolate
from .exposure import _clock, _weight
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .history_ensemble import _losses
from .horizon import _chain, _checkpoint, _handoff
from .matched_exposure import _interpolate
from .normalized_transfer import CHILD, METRICS, RUNS, SAVES, Forecast, Windows, _point
from .policy_comparison import _identity

DEVELOPMENT_HASH = "0e41b287efcad16403609c7b61e8a3c7766617ca598dc330aaedf709d8aa31af"
EXTENSIONS = {
    "d1024": "cg169-d1024-65k-x16-1024-direct4k-growing-from768-9b88341f",
    "d1536": "cg169-d1536-65k-x16-2560-direct4k-growing-n4cp4-from768-28e69004",
    "d2048": "cg169-d2048-65k-x16-6144-direct4k-growing-gb200-from4096-d3b77102",
}
ORIGINS = RUNS | {"d2048": CHILD}
PARENTS = {CHILD: RUNS["d2048"], **{name: ORIGINS[size] for size, name in EXTENSIONS.items()}}
PREFIX = {"d1536": (128, 256, 384, 512, 768), "d2048": (512, 1024, 1850, 2048, 2362, 3072, 3386, 4096)}
TARGETS = {"d1536": (1024, 1280, 1536, 1664, 1792, 2048, 2304, 2560), "d2048": tuple(range(4352, 6145, 256))}
ANCHOR = {"d1536": 256, "d2048": 2048}


@dataclass(frozen=True)
class LongForecast(Forecast):
    panel: str
    domain: str
    origin_pilot: str
    target_pilot: str
    minus_blend_max_error: Estimate | None


def _path(root: Path, tag: str, size: str, t: int) -> Path:
    conditional = tag != "p65" and size == "d2048" and t != 1024
    prefix = "p65" if tag == "p65" else ("cond" if conditional else "l") + tag
    suffix = "tok" if conditional else "a"
    return root / f"cg169-{prefix}-{size}-65x16gd4k-u{t}-{suffix}.jsonl"


def _read(
    root: Path, panel: Panel, tag: str, sources: tuple[str, ...], plan: dict[str, tuple[int, ...]]
) -> dict[str, Curve]:
    files = {}
    for size, steps in plan.items():
        paths = [_path(root, tag, size, t) for t in steps]
        run = _chain(paths, list(steps), PARENTS)
        expected = ORIGINS[size]
        if size in EXTENSIONS and steps[-1] > (4096 if size == "d2048" else 768):
            expected = EXTENSIONS[size]
        if run.name != expected or run.attention != ATTENTION or run.location[1] != "2026.12.23":
            raise ValueError(f"Unexpected pilot or attention for {size} in {tag}")
        for t, path in zip(steps, paths, strict=True):
            scores = _select(path, ("4k",), sources)
            if path.name.endswith("-tok.jsonl"):
                _identity(path)
                _losses(path, scores)
            files[size, t] = scores

    base = next(iter(files.values()))
    if next(iter(base.values())).dataset_hash != panel.sha256:
        raise ValueError(f"Unexpected panel digest in {tag}")
    _check_corpus(panel.corpus, base, ("4k",), sources, 0)
    for scores in files.values():
        _check_match(base, scores)
        if any(row.n_tokens != base[key].n_tokens for key, row in scores.items()):
            raise ValueError(f"Changed target token counts in {tag}")
    curves = {}
    for source in sources:
        rows = [row for (s, _, cap), row in sorted(base.items()) if s == source and cap == "4k"]
        # Reuse the exact document draws across every file. A fixed product
        # shape keeps forecasts unchanged when extra verification files appear.
        curve = {}
        for key, scores in files.items():
            short, full = _draws(rows, [scores], RESAMPLES, SEED + (tag != "p65"))["micro"].T
            curve[key] = np.stack([short, full, short - full], axis=-1)
        curves[source] = curve
    return curves


def _predict(
    curve: Curve,
    size: str,
    target: int,
    rate_weight: float,
    donors: dict[str, tuple[int, ...]],
    windows: Windows,
    steps: tuple[int, ...],
) -> dict[str, np.ndarray]:
    hold = curve[size, steps[-1]]
    values = np.stack([curve[size, t] for t in steps], axis=-1)
    fits = extrapolate(list(steps), target, values.reshape(-1, 3))
    inverse = fits["power-0.5"].reshape(hold.shape)
    changes = []
    for donor, (a, b) in windows.items():
        clock = {t: float(t) for t in donors[donor]}
        samples = np.stack([curve[donor, t] for t in clock], axis=1)
        changes.append(_interpolate(clock, b, samples) - _interpolate(clock, a, samples))
    mean = hold + np.mean(changes, axis=0)
    predictions = {
        "hold": hold,
        "log": fits["log"].reshape(hold.shape),
        "inverse_root": inverse,
        "rate": hold + rate_weight * (hold - curve[size, ANCHOR[size]]),
        "fraction": mean,
        "fraction_nearest": hold + changes[-1],
        "blend": (inverse + mean) / 2,
    }
    if size == "d2048":
        pair = hold + np.mean(changes[:2], axis=0)
        predictions.update(fraction_without_d1536=pair, blend_without_d1536=(inverse + pair) / 2)
    return predictions


def fit(
    root: Path,
    development: Panel,
    books: Panel,
    code: Panel,
    recipient: str,
    *,
    extended_d1024: bool = False,
    origin: int | None = None,
    verify: tuple[int, ...] = (),
) -> Iterator[LongForecast]:
    """Forecast fixed horizons and score only explicitly requested observations."""
    prefix = PREFIX[recipient]
    targets = TARGETS[recipient]
    donors = {"d768": tuple(SAVES), "d1024": tuple(SAVES)}
    if extended_d1024 or recipient == "d2048":
        donors["d1024"] = (*SAVES, 896, 1024)
    else:
        targets = targets[:-2]
    if recipient == "d2048":
        donors["d1536"] = (*PREFIX["d1536"], *TARGETS["d1536"])
    if origin is None:
        origin = prefix[-1]
    if origin not in (prefix[-1], *targets[:-1]):
        raise ValueError("Choose a registered forecast origin with a later target")
    prefix = (*prefix, *(t for t in targets if t <= origin))
    targets = tuple(t for t in targets if t > origin)
    if not set(verify) <= set(targets):
        raise ValueError("Verification requires a supported target. For late d1536 add --extended-d1024")
    plan = donors | {recipient: (*prefix, *sorted(set(verify)))}
    panels = {
        "development": _read(root, development, "p65", DOMAINS, plan),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), plan),
            **_read(root, code, "project65", ("code",), plan),
        },
    }
    for curves in panels.values():
        curves["book_code"] = {key: (y + curves["code"][key]) / 2 for key, y in curves["book"].items()}

    run = _checkpoint(_path(root, "p65", recipient, origin))
    start = _handoff(recipient, "ctx16k")
    exposure = _clock(run, start, [ANCHOR[recipient], origin, *targets])
    for target in targets:
        weight = _weight(exposure[ANCHOR[recipient]], exposure[origin], exposure[target])
        windows = {}
        for size in donors:
            base = _handoff(size, "ctx16k")
            windows[size] = (origin * base / start, target * base / start)
        nearest = next(reversed(donors))
        support = {"fraction": windows, "blend": windows, "fraction_nearest": {nearest: windows[nearest]}}
        if recipient == "d2048":
            pair = {s: windows[s] for s in ("d768", "d1024")}
            support.update(fraction_without_d1536=pair, blend_without_d1536=pair)
        for panel, curves in panels.items():
            for domain, curve in curves.items():
                forecasts = _predict(curve, recipient, target, weight, donors, windows, prefix[-3:])
                actual = curve.get((recipient, target))
                worst = {}
                if actual is not None:
                    worst = {name: abs(y - actual).max(axis=1) for name, y in forecasts.items()}
                for name, y in forecasts.items():
                    error = None
                    if actual is not None:
                        error = {k: _estimate(x) for k, x in zip(METRICS, (y - actual).T, strict=True)}
                    yield LongForecast(
                        panel=panel,
                        domain=domain,
                        recipient=recipient,
                        origin=origin,
                        target=target,
                        origin_pilot=run.name,
                        target_pilot=EXTENSIONS[recipient],
                        method=name,
                        donor_updates=support.get(name, {}),
                        forecast=_point(y),
                        actual=_point(actual) if actual is not None else None,
                        error=error,
                        max_absolute_error=float(worst[name][0]) if worst else None,
                        minus_hold_max_error=_estimate(worst[name] - worst["hold"]) if worst else None,
                        minus_fraction_max_error=_estimate(worst[name] - worst["fraction"]) if worst else None,
                        minus_blend_max_error=_estimate(worst[name] - worst["blend"]) if worst else None,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", choices=PREFIX, required=True)
    parser.add_argument("--extended-d1024", action="store_true")
    parser.add_argument("--origin", type=int)
    parser.add_argument("--verify", nargs="+", type=int, default=())
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        extended_d1024=args.extended_d1024,
        origin=args.origin,
        verify=tuple(args.verify),
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
