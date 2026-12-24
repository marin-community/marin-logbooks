# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replay normalized_transfer on the independent book and project-code panels.

    uv run python -m logbooks.169-mochiko-context.fresh_transfer \
        --root scratch/scores --books /tmp/m169-crossbooks65-v1.jsonl.gz \
        --code /tmp/m169-project65-v1.jsonl.gz --recipient d1536 --origin 128

Add --verify 256 512 768 to reveal those outcomes. For d2048, optionally
add --include-d1536 once the third donor has all eight scores. Late d2048
scores come from conditional_bias, taking only native loss at 4K and full.
The 1024-update score and all earlier scores except d2048/512 use measure.

Pool bytes per domain, average domains equally and resample documents
jointly across widths, checkpoints and views. Signed errors are predictions
minus observations. Negative differences in maximum absolute error favor
the named method. Intervals condition on these training runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_match, _draws, _estimate, _select
from .direct_transfer import ATTENTION, TARGETS, Curve, Panel, _panel
from .history_ensemble import _losses
from .horizon import _chain, _checkpoint
from .normalized_transfer import CHILD, METRICS, RUNS, SAVES, Forecast, _point, _predict, _schedule, _windows
from .policy_comparison import _identity

CONDITIONAL = (512, 1850, 2048, 2362, 3072, 3386, 4096)
BOOKS_HASH = "fd4e86c88bd785837860b9f48c93040ba5678811936416348dd6514c793f9248"
CODE_HASH = "e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01"


@dataclass(frozen=True)
class FreshForecast(Forecast):
    domain: str
    donor_pilots: dict[str, str]
    origin_pilot: str
    target_pilot: str
    target_evaluator: str
    minus_raw_max_error: Estimate | None


def _conditional(size: str, update: int) -> bool:
    return size == "d2048" and update in CONDITIONAL


def _path(root: Path, tag: str, size: str, update: int) -> Path:
    prefix, suffix = ("cond", "tok") if _conditional(size, update) else ("l", "a")
    return root / f"cg169-{prefix}{tag}-{size}-65x16gd4k-u{update}-{suffix}.jsonl"


def _pilot(size: str, t: int) -> str:
    return CHILD if size == "d2048" and t > 2048 else RUNS[size]


def _read(
    root: Path, books: Panel, code: Panel, donors: list[str], recipient: str, updates: list[int]
) -> dict[str, Curve]:
    curves = {}
    for source, tag, panel in (("book", "crossbooks65", books), ("code", "project65", code)):
        plan = {size: list(SAVES) for size in donors}
        native = _panel(root, panel, f"l{tag}", (source,), plan, SEED + 1)[source]
        curve = {key: values[:, :3] for key, values in native.items()}
        # Pair the two common views with a donor already validated against the corpus.
        base = _select(_path(root, tag, donors[0], min(SAVES)), ("4k",), (source,))
        rows = [row for key, row in sorted(base.items()) if key[2] == "4k"]
        paths = [_path(root, tag, recipient, t) for t in updates]
        run = _chain(paths, updates, {CHILD: RUNS["d2048"]})
        if run.name != _pilot(recipient, updates[-1]) or run.attention != ATTENTION or run.location[1] != "2026.12.23":
            raise ValueError(f"Unexpected direct growing pilot or attention for {recipient} in {tag}")
        for t, path in zip(updates, paths, strict=True):
            scores = _select(path, ("4k",), (source,))
            _check_match(base, scores)
            if any(row.n_tokens != base[key].n_tokens for key, row in scores.items()):
                raise ValueError(f"Changed target token counts in {path}")
            if _conditional(recipient, t):
                _identity(path)
                _losses(path, scores)
            # Same sorted UIDs, source and seed reproduce the donor draws. Keep
            # the matrix shape fixed when optional verification paths are added.
            short, full = _draws(rows, [scores], RESAMPLES, SEED + 1)["micro"].T
            curve[recipient, t] = np.stack([short, full, short - full], axis=-1)
        curves[source] = curve
    curves["book_code"] = {key: (y + curves["code"][key]) / 2 for key, y in curves["book"].items()}
    return curves


def fit(
    root: Path,
    books: Panel,
    code: Panel,
    recipient: str,
    origin: int,
    *,
    verify: tuple[int, ...] = (),
    include_d1536: bool = False,
) -> Iterator[FreshForecast]:
    """Forecast with smaller donors and open only explicitly requested outcomes."""
    if origin not in (128, 256) or recipient not in ("d1536", "d2048") or (include_d1536 and recipient != "d2048"):
        raise ValueError("Expected origin 128 or 256 and a recipient larger than all donors")
    endpoints = sorted((*CONDITIONAL, 1024)) if recipient == "d2048" else TARGETS
    targets = [t for t in endpoints if t > origin]
    if not set(verify) <= set(targets):
        raise ValueError("Verification needs a registered target after the origin")
    sizes = ["d768", "d1024", "d1536"] if include_d1536 else ["d768", "d1024"]
    steps = [32, 64, 128] if origin == 128 else [64, 128, 256]
    curves = _read(root, books, code, sizes, recipient, [*steps, *sorted(set(verify))])
    run = _checkpoint(_path(root, "crossbooks65", recipient, origin))
    schedule = _schedule(run, targets[-1])
    donors = {size: _schedule(_checkpoint(_path(root, "crossbooks65", size, max(SAVES))), max(SAVES)) for size in sizes}
    for target in targets:
        windows = _windows(schedule, donors, origin, target)
        for domain, curve in curves.items():
            local = np.stack([curve[recipient, t] for t in steps], axis=1)
            by_size = {size: np.stack([curve[size, t] for t in SAVES], axis=1) for size in sizes}
            predictions = _predict(steps, target, local, by_size, windows)
            actual = curve.get((recipient, target))
            worst = {}
            if actual is not None:
                worst = {name: abs(y - actual).max(axis=1) for name, y in predictions.items()}
            for method, y in predictions.items():
                error = None
                if actual is not None:
                    error = {name: _estimate(x) for name, x in zip(METRICS, (y - actual).T, strict=True)}
                support = windows.get(method, {})
                yield FreshForecast(
                    recipient=recipient,
                    origin=origin,
                    target=target,
                    domain=domain,
                    method=method,
                    donor_updates=support,
                    donor_pilots={size: RUNS[size] for size in support},
                    origin_pilot=run.name,
                    target_pilot=_pilot(recipient, target),
                    target_evaluator="conditional_native" if _conditional(recipient, target) else "measure",
                    forecast=_point(y),
                    actual=_point(actual) if actual is not None else None,
                    error=error,
                    max_absolute_error=float(worst[method][0]) if worst else None,
                    minus_hold_max_error=_estimate(worst[method] - worst["hold"]) if worst else None,
                    minus_fraction_max_error=_estimate(worst[method] - worst["fraction"]) if worst else None,
                    minus_raw_max_error=_estimate(worst[method] - worst["raw"]) if "raw" in worst else None,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", required=True, choices=("d1536", "d2048"))
    parser.add_argument("--origin", type=int, required=True, choices=(128, 256))
    parser.add_argument("--include-d1536", action="store_true")
    parser.add_argument("--verify", nargs="+", type=int, default=())
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        args.origin,
        verify=tuple(args.verify),
        include_d1536=args.include_d1536,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
