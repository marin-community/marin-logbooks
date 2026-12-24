# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast direct 65K losses with a common power law fitted only on smaller widths.

    uv run python -m logbooks.169-mochiko-context.shared_shape \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d2048 --origin 4096

Use d1536 origins 768 (default), 1280 or 2048, and d2048 origins 4096
(default) or 4608. Freeze the forecasts before adding e.g. --verify 5120 6144.
All donors include the d1024 continuation. Use only donor saves with
x = updates / 4K steps in [.002, .04], with equal total weight per width.

For short and full BPB fit y = a_width + b * (1 - (x / .01)**(-p)) / p,
with the log limit for p = 0. Minimize squared error on 4K, full and their
difference G4 jointly over p = 0, .05, ..., 1.50. Slopes are common across
widths. Estimate the recipient intercept a at x = .01 from its last three residuals.
Shared_last uses only the last. Fixed_log and fixed_inverse_root refit
the slopes at p = 0 and .5. Raw refits p and b on the same donor saves
using d1024's 4K step count for every denominator. Hold and blend are the
corresponding long_transfer baselines.

Fit each panel and domain independently. Book_code first pools bytes within
source, then averages sources equally. Errors are forecast minus measured.
Negative differences favor the row on maximum absolute error across the
three metrics. Paired document intervals refit the grid on every draw,
conditioning on the trained runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .direct_transfer import DOMAINS, Curve, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .horizon import _handoff
from .long_transfer import DEVELOPMENT_HASH, EXTENSIONS, ORIGINS, PREFIX, TARGETS, _predict, _read
from .normalized_transfer import SAVES, _point
from .odds_transfer import _estimates

ORIGIN_STEPS = {"d1536": (768, 1280, 2048), "d2048": (4096, 4608)}
POWERS = np.arange(31) / 20
X0 = 0.01
type Donors = dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class Projection:
    p: Estimate
    a: dict[str, Estimate]
    b: dict[str, Estimate]
    levels: np.ndarray


@dataclass(frozen=True)
class Forecast:
    panel: str
    domain: str
    recipient: str
    origin: int
    target: int
    origin_pilot: str
    target_pilot: str
    method: str
    donor_updates: Donors
    p: Estimate | None
    a: dict[str, Estimate] | None
    b: dict[str, Estimate] | None
    forecast: dict[str, float]
    actual: dict[str, float] | None
    error: dict[str, Estimate] | None
    max_absolute_error: float | None
    minus_hold_max_error: Estimate | None
    minus_blend_max_error: Estimate | None
    minus_shared_max_error: Estimate | None


def _donors(recipient: str) -> Donors:
    saves = {"d768": tuple(SAVES), "d1024": (*SAVES, 896, 1024)}
    if recipient == "d2048":
        saves["d1536"] = (*PREFIX["d1536"], *TARGETS["d1536"])
    return {
        size: tuple(t for t in steps if 0.002 <= t / _handoff(size, "ctx16k") <= 0.04) for size, steps in saves.items()
    }


def _basis(size: str, steps: tuple[int, ...], raw: bool) -> np.ndarray:
    x = np.asarray(steps) / _handoff("d1024" if raw else size, "ctx16k")
    log_x = np.log(x / X0)
    p = POWERS[1:, None]
    return np.vstack((log_x, -np.expm1(-p * log_x) / p))


def _grid(curve: Curve, donors: Donors, raw: bool) -> tuple[np.ndarray, np.ndarray]:
    # Center per width. Retain only grid x draw x 2 cross-products, never a
    # grid x checkpoint x draw residual array.
    variance = np.zeros(len(POWERS))
    cross = np.zeros((len(POWERS), len(next(iter(curve.values()))), 2))
    for size, steps in donors.items():
        if len(steps) < 3:
            raise ValueError(f"Need at least three retained observations for {size}")
        x = _basis(size, steps, raw)
        x -= x.mean(axis=1, keepdims=True)
        y = np.stack([curve[size, t][:, :2] for t in steps])
        y -= y.mean(axis=0)
        variance += (x * x).mean(axis=1)
        cross += np.einsum("pt,tdm->pdm", x, y) / len(steps)

    # G4 is a linear contrast of levels with the same design. It changes
    # exponent selection, while its fitted slope equals b_short - b_full.
    short, full = cross.transpose(2, 0, 1)
    explained = (short**2 + full**2 + (short - full) ** 2) / variance[:, None]
    return explained.argmax(axis=0), cross / variance[:, None, None]


def _metrics(y: np.ndarray) -> np.ndarray:
    return np.concatenate((y, y[..., :1] - y[..., 1:]), axis=-1)


def project(
    curve: Curve, donors: Donors, recipient: str, recent: tuple[int, ...], targets: tuple[int, ...]
) -> dict[str, Projection]:
    """Fit donor shapes and forecast [draw, target, metric] levels from three recipient observations."""
    y = np.stack([curve[recipient, t][:, :2] for t in recent], axis=1)
    predictions = {}
    for raw in (False, True):
        best, slopes = _grid(curve, donors, raw)
        choices = (
            {"raw": best}
            if raw
            else {
                "shared": best,
                "shared_last": best,
                "fixed_log": np.zeros_like(best),
                "fixed_inverse_root": np.full_like(best, np.searchsorted(POWERS, 0.5)),
            }
        )
        basis = _basis(recipient, (*recent, *targets), raw)
        for method, indices in choices.items():
            b = slopes[indices, np.arange(len(indices))]
            x = basis[indices]
            n = 1 if method == "shared_last" else len(recent)
            a = y[:, -n:].mean(axis=1) - b * x[:, len(recent) - n : len(recent)].mean(axis=1, keepdims=True)
            levels = a[:, None, :] + b[:, None, :] * x[:, len(recent) :, None]
            predictions[method] = Projection(
                p=_estimate(POWERS[indices]),
                a=_estimates(_metrics(a)),
                b=_estimates(_metrics(b)),
                levels=_metrics(levels),
            )
    return predictions


def fit(
    root: Path,
    development: Panel,
    books: Panel,
    code: Panel,
    recipient: str,
    *,
    origin: int | None = None,
    verify: tuple[int, ...] = (),
) -> Iterator[Forecast]:
    """Forecast every later registered save, opening only named recipient outcomes."""
    if origin is None:
        origin = ORIGIN_STEPS[recipient][0]
    if origin not in ORIGIN_STEPS[recipient]:
        raise ValueError(f"Expected one of {ORIGIN_STEPS[recipient]} for {recipient}")
    prefix = (*PREFIX[recipient], *(t for t in TARGETS[recipient] if t <= origin))
    targets = tuple(t for t in TARGETS[recipient] if t > origin)
    if not set(verify) <= set(targets):
        raise ValueError("Verification requires a registered target after the origin")
    donors = _donors(recipient)
    plan = donors | {recipient: (*prefix, *sorted(set(verify)))}
    panels = {
        "development": _read(root, development, "p65", DOMAINS, plan),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), plan),
            **_read(root, code, "project65", ("code",), plan),
        },
    }
    origin_pilot = ORIGINS[recipient] if origin == PREFIX[recipient][-1] else EXTENSIONS[recipient]
    start = _handoff(recipient, "ctx16k")
    bases = {s: _handoff(s, "ctx16k") for s in donors}
    for panel, curves in panels.items():
        curves["book_code"] = {key: (y + curves["code"][key]) / 2 for key, y in curves["book"].items()}
        for domain, curve in curves.items():
            models = project(curve, donors, recipient, prefix[-3:], targets)
            for i, target in enumerate(targets):
                windows = {s: (origin * base / start, target * base / start) for s, base in bases.items()}
                # Hold and blend depend only on the raw-step and donor inputs to _predict.
                baselines = _predict(curve, recipient, target, 0.0, donors, windows, prefix[-3:])
                levels = {name: model.levels[:, i] for name, model in models.items()}
                levels.update(hold=baselines["hold"], blend=baselines["blend"])
                actual = curve.get((recipient, target))
                worst = {} if actual is None else {k: abs(y - actual).max(axis=1) for k, y in levels.items()}
                for method, y in levels.items():
                    model = models.get(method)
                    yield Forecast(
                        panel=panel,
                        domain=domain,
                        recipient=recipient,
                        origin=origin,
                        target=target,
                        origin_pilot=origin_pilot,
                        target_pilot=EXTENSIONS[recipient],
                        method=method,
                        donor_updates=donors,
                        p=model.p if model else None,
                        a=model.a if model else None,
                        b=model.b if model else None,
                        forecast=_point(y),
                        actual=_point(actual) if actual is not None else None,
                        error=_estimates(y - actual) if actual is not None else None,
                        max_absolute_error=float(worst[method][0]) if worst else None,
                        minus_hold_max_error=_estimate(worst[method] - worst["hold"]) if worst else None,
                        minus_blend_max_error=_estimate(worst[method] - worst["blend"]) if worst else None,
                        minus_shared_max_error=_estimate(worst[method] - worst["shared"]) if worst else None,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", choices=ORIGIN_STEPS, required=True)
    parser.add_argument("--origin", type=int)
    parser.add_argument("--verify", nargs="+", type=int, default=())
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        origin=args.origin,
        verify=tuple(args.verify),
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
