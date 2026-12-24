# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the staged D2048 262K trajectory using the direct trajectory.

    uv run python -m logbooks.169-mochiko-context.recipe_262 \
        --panel cross --origin 256 --target 512 --mean --exclude-overlap

Both continuations start at absolute step 224884 with different 65K parents.
Transfer adds the direct origin-to-target change to the staged origin.
Equivalently it adds the staged-minus-direct origin offset to the observed
direct target. Half_offset adds half that offset and copy adds none.
Hold carries the staged origin forward. Log and inverse_root use only the
last three staged saves where available. Only --verify opens the staged
target. This comparison requires a measured direct target at the same cost.

Use --mean for uniform four-save weight averages on cross or fresh, and
omit it for raw cross evaluations. Score aliases can include conditional
corrections. Only native bits enter these paired comparisons. Pool bytes
within source, average books and projects equally, and resample documents
jointly across recipes and saves. Errors subtract observations. Negative
minus_hold favors the method on maximum absolute error over five metrics.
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
from .direct_262 import DIRECT_END, LONG_TARGETS, PILOTS, STAGED_END
from .direct_transfer import Panel
from .doubling_262 import Metrics, Verification, _verify
from .horizon_262 import METRICS, _summary
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .matched_exposure import CONTINUATION, DEFAULT
from .mean_262 import WINDOWS
from .mean_doubling import SIZE, _forecast
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .train import D2048_65K_STEP, DIRECT_65K

ORIGINS = (128, *LONG_TARGETS[:-1])


@dataclass(frozen=True)
class Result:
    origin: int
    target: int
    mean: bool
    staged_prefix: tuple[int, ...]
    windows: dict[int, tuple[int, ...]]
    checkpoints: dict[str, dict[int, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    forecast: dict[str, dict[str, Metrics]]
    verification: dict[str, Verification]


def _save(branch: str, step: int) -> str:
    if branch == "direct":
        run = PILOTS[SIZE] if step <= 128 else DIRECT_END
        start = DIRECT_65K[SIZE][1]
    else:
        run = DEFAULT if step <= 32 else CONTINUATION if step <= 128 else STAGED_END
        start = D2048_65K_STEP
    return _checkpoint(f"grug/{run}", start + step)


def _identity(path: Path, branch: str, window: tuple[int, ...], manifests: dict[str, Endpoint]) -> str:
    if len(window) == 1:
        return _save(branch, window[0])
    identity = _mean_id(path, [_save(branch, t) for t in window])
    with path.open() as rows:
        for item in json.loads(next(rows))["temporal_sources"]:
            endpoint = Endpoint(**item)
            if manifests.setdefault(endpoint.path, endpoint) != endpoint:
                raise ValueError(f"Changed metadata across overlapping means in {path}")
    return identity


@dataclass(frozen=True)
class Trajectories:
    windows: dict[int, tuple[int, ...]]
    checkpoints: dict[str, dict[int, str]]
    documents: dict[str, int]
    draws: dict[str, dict[str, dict[int, np.ndarray]]]


def trajectories(
    root: Path,
    panels: dict[str, Panel],
    steps: dict[str, tuple[int, ...]],
    *,
    mean: bool,
    exclude_overlap: str | None,
) -> Trajectories:
    """Match all requested direct and staged saves on a shared bootstrap of each source."""
    if not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Select a complete cross or fresh panel")
    if "project262" not in panels and (exclude_overlap is not None or not mean):
        raise ValueError("Raw scores and overlap exclusion require cross")
    windows = {t: WINDOWS[SIZE, t] if mean else (t,) for updates in steps.values() for t in updates}
    reference, checkpoints, manifests, documents = {}, {}, {}, {}
    draws: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    for branch, updates in steps.items():
        stem = ("dir" if branch == "direct" else "ih") + ("mean" if mean else "")
        checkpoints[branch] = {}
        for step in updates:
            scores: Scores = {}
            for tag, panel in panels.items():
                source = PANELS[tag][0]
                path = root / f"cg169-{tag}-{SIZE}-262x16{stem}-u{step}-a.jsonl"
                identity = _identity(path, branch, windows[step], manifests)
                if checkpoints[branch].setdefault(step, identity) != identity:
                    raise ValueError(f"Different mean manifests across domains in {path}")
                data = _scores(path, panel, source, SIZE, identity)
                if tag not in reference:
                    _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                    reference[tag] = data
                else:
                    _check_match(reference[tag], data)
                    if any(row.n_tokens != reference[tag][key].n_tokens for key, row in data.items()):
                        raise ValueError(f"Changed target token counts in {path}")
                if tag == "project262" and exclude_overlap is not None:
                    skip = overlapping_uid(panel.sha256, (r.uid for r in data.values()), exclude_overlap)
                    data = {k: row for k, row in data.items() if row.uid != skip}
                    if not data:
                        raise ValueError("Exclusion would leave an empty project panel")
                documents[source] = sum(row.condition == "full" for row in data.values())
                scores.update(data)

            # Sorting UIDs and seeding by source gives identical draws while
            # separate reductions leave the forecast invariant under verification.
            for source, views in _samples(scores, ["book", "code"], list(METRICS[:3]), [scores]).items():
                views["G64"] = views["64k"] - views["full"]
                values = np.column_stack([views[m] for m in METRICS])
                draws.setdefault(source, {}).setdefault(branch, {})[step] = values

    return Trajectories(windows, checkpoints, documents, draws)


def fit(
    root: Path,
    panels: dict[str, Panel],
    origin: int,
    target: int,
    *,
    mean: bool = False,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Transfer one observed direct change while keeping the staged outcome sealed."""
    if origin not in ORIGINS or target not in LONG_TARGETS or target <= origin:
        raise ValueError("Choose a registered origin and a later target")
    # At mean origin 128 a three-point fit would require a nonexistent u32 mean.
    prefix = (origin,) if mean and origin == 128 else (origin // 4, origin // 2, origin)
    steps = {"direct": (origin, target), "staged": (*prefix, target) if verify else prefix}
    data = trajectories(root, panels, steps, mean=mean, exclude_overlap=exclude_overlap)
    forecast, verification = {}, {}
    for source, views in data.draws.items():
        direct, staged = views["direct"], views["staged"]
        offset = staged[origin] - direct[origin]
        predictions = {
            "transfer": direct[target] + offset,
            "half_offset": direct[target] + 0.5 * offset,
            "copy": direct[target],
            "hold": staged[origin],
        }
        if len(prefix) == 3:
            predictions.update(_forecast(prefix, target, staged))
        forecast[source] = {key: _summary(x) for key, x in predictions.items()}
        if verify:
            verification[source] = _verify(predictions, staged[target])
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(
        origin,
        target,
        mean,
        prefix,
        data.windows,
        data.checkpoints,
        hashes,
        data.documents,
        exclude_overlap,
        forecast,
        verification,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--origin", type=int, choices=ORIGINS, required=True)
    parser.add_argument("--target", type=int, choices=LONG_TARGETS, required=True)
    parser.add_argument("--mean", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.origin,
        args.target,
        mean=args.mean,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
