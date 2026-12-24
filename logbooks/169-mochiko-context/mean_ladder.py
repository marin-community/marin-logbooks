# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast later direct 262K four-save means from three rolling means.

    uv run python -m logbooks.169-mochiko-context.mean_ladder \
        --panel cross --recipient d1536 --origin 128 --exclude-overlap

Use recipient means ending at U/4, U/2 and U plus complete grids at strictly
smaller widths. Only --verify T [T ...] opens the named later recipient means.
Fraction adds the average smaller-width change at equal fractions of each
width's nominal budget. Interpolate donor levels in log updates within observed
support. Relative transfers changes in G64 / BPB64 and short-loss changes
divided by donor-origin BPB64. Scale the latter by recipient-origin BPB64,
then apply the predicted gain ratio to the new 64K level to recover full BPB.

Pool bytes per source and average the source forecasts equally. Intervals
resample paired documents conditional on these overlapping means. Errors
subtract observations. Negative minus_hold favors the method on maximum
absolute error across all five metrics. D768 has only local forecasts.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import _check_corpus, _check_match
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_262 import BUDGETS, DIRECT_END, LONG_TARGETS, PILOTS, Curve, _at
from .direct_transfer import Panel
from .doubling_262 import Metrics, Verification, _verify
from .horizon_262 import GRID, METRICS, Span, _summary
from .long_books import HISTORY_GRID
from .long_interleave import _identity
from .mean_doubling import _forecast
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import SAVES, _source_paths
from .train import DIRECT_65K

MEANS = {size: steps[SAVES - 1 :] for size, steps in GRID.items()}
ORIGINS = {size: steps[2:-1] for size, steps in MEANS.items()}
type Curves = dict[str, Curve]


@dataclass(frozen=True)
class Result:
    recipient: str
    origin: int
    prefix: tuple[int, ...]
    support: dict[int, dict[str, Span]]
    checkpoints: dict[str, dict[int, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    forecast: dict[str, dict[int, dict[str, Metrics]]]
    verification: dict[str, dict[int, Verification]]


def _paths(size: str, t: int) -> list[str]:
    end = GRID[size].index(t) + 1
    absolute = [DIRECT_65K[size][1] + u for u in GRID[size][end - SAVES : end]]
    pilot = DIRECT_END if size == "d2048" and t in LONG_TARGETS else PILOTS[size]
    return list(_source_paths(_checkpoint(f"grug/{pilot}", absolute[-1]), absolute))


def _read(
    root: Path,
    panels: dict[str, Panel],
    plan: dict[str, tuple[int, ...]],
    exclude_overlap: str | None,
) -> tuple[dict[str, dict[int, str]], dict[str, int], dict[str, Curves]]:
    checkpoints, documents, reference, manifests = {}, {}, {}, {}
    draws: dict[str, Curves] = {}
    for size, steps in plan.items():
        checkpoints[size] = {}
        for t in steps:
            paths = _paths(size, t)
            for tag, panel in panels.items():
                source = PANELS[tag][0]
                path = root / f"cg169-{tag}-{size}-262x16dirmean-u{t}-a.jsonl"
                identity = _identity(path, paths, manifests)
                if checkpoints[size].setdefault(t, identity) != identity:
                    raise ValueError(f"Different mean manifests across domains in {path}")
                data = _scores(path, panel, source, size, identity)
                if tag not in reference:
                    _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                    reference[tag] = data
                else:
                    _check_match(reference[tag], data)
                    if any(row.n_tokens != reference[tag][k].n_tokens for k, row in data.items()):
                        raise ValueError(f"Changed target token counts in {path}")
                if tag == "project262" and exclude_overlap is not None:
                    skip = overlapping_uid(panel.sha256, (r.uid for r in data.values()), exclude_overlap)
                    data = {k: row for k, row in data.items() if row.uid != skip}
                    if not data:
                        raise ValueError("Exclusion would leave an empty project panel")
                documents[source] = sum(row.condition == "full" for row in data.values())
                # Sorted IDs and fixed seeds pair every window. Separate reductions
                # keep the forecast bitwise invariant when targets are verified.
                views = _samples(data, [source], list(METRICS[:3]), [data])[source]
                views["G64"] = views["64k"] - views["full"]
                draws.setdefault(source, {}).setdefault(size, {})[t] = np.column_stack([views[m] for m in METRICS])
    return checkpoints, documents, draws


def _predict(
    prefix: tuple[int, ...], target: int, history: Curve, donors: Curves, support: dict[str, Span]
) -> dict[str, np.ndarray]:
    predictions = _forecast(prefix, target, history)
    if not support:
        return predictions
    anchor = predictions["hold"]
    increments, short, ratios = [], [], []
    for size, (a, b) in support.items():
        first, last = _at(donors[size], a), _at(donors[size], b)
        if any(np.any(x[:, 2] <= 0) for x in (first, last, anchor)):
            raise ValueError("Relative transfer needs positive 64K BPB")
        increments.append(last[:, :4] - first[:, :4])
        short.append((last[:, :3] - first[:, :3]) / first[:, 2:3])
        ratios.append(last[:, 4] / last[:, 2] - first[:, 4] / first[:, 2])
    levels = anchor[:, :4] + np.mean(increments, axis=0)
    predictions["fraction"] = np.column_stack((levels, levels[:, 2] - levels[:, 3]))
    scaled = anchor[:, :3] + anchor[:, 2:3] * np.mean(short, axis=0)
    gain = scaled[:, 2] * (anchor[:, 4] / anchor[:, 2] + np.mean(ratios, axis=0))
    predictions["relative"] = np.column_stack((scaled, scaled[:, 2] - gain, gain))
    return predictions


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    origin: int,
    verify: tuple[int, ...] = (),
    *,
    exclude_overlap: str | None = None,
) -> Result:
    """Predict all later means, restricting recipient access to the prefix and named targets."""
    if origin not in ORIGINS.get(recipient, ()) or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Select a valid rolling origin and a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires the cross panel")
    targets = [t for t in MEANS[recipient] if t > origin]
    if len(set(verify)) != len(verify) or not set(verify) <= set(targets):
        raise ValueError("Verify only distinct later means")
    prefix = (origin // 4, origin // 2, origin)
    donors = {size: times for size, times in MEANS.items() if BUDGETS[size] < BUDGETS[recipient]}
    plan = {recipient: (*prefix, *verify), **donors}
    checkpoints, documents, draws = _read(root, panels, plan, exclude_overlap)
    support, forecast, verification = {}, {}, {}
    for target in targets:
        spans = {}
        for size, times in donors.items():
            a, b = (t * BUDGETS[size] / BUDGETS[recipient] for t in (origin, target))
            if times[0] <= a < b <= times[-1]:
                spans[size] = (a, b)
        support[target] = spans
        predictions, truth = {}, {}
        for source, curves in draws.items():
            history = {t: curves[recipient][t] for t in prefix}
            predictions[source] = _predict(prefix, target, history, {s: curves[s] for s in donors}, spans)
            if target in verify:
                truth[source] = curves[recipient][target]
        predictions["book_code"] = {k: (v + predictions["code"][k]) / 2 for k, v in predictions["book"].items()}
        if target in verify:
            truth["book_code"] = (truth["book"] + truth["code"]) / 2
        for source, methods in predictions.items():
            forecast.setdefault(source, {})[target] = {k: _summary(v) for k, v in methods.items()}
            if source in truth:
                verification.setdefault(source, {})[target] = _verify(methods, truth[source])
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(
        recipient, origin, prefix, support, checkpoints, hashes, documents, exclude_overlap, forecast, verification
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=MEANS, required=True)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--verify", type=int, nargs="+", default=())
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        args.origin,
        tuple(args.verify),
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
