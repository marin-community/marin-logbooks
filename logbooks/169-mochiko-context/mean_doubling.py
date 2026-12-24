# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict the next D2048 direct 262K four-save mean from three previous means.

    uv run python -m logbooks.169-mochiko-context.mean_doubling \
        --panel cross --origin 256 --exclude-overlap

Use native bits in cg169-{tag}-d2048-262x16dirmean-u{step}-a.jsonl.
Conditional score aliases are valid when they retain the native bits.
Only --verify opens the next mean. The primary log and inverse_root fits
use the last three endpoint updates, including the actual distance to
the final target at 1833. Hold copies the latest mean.

Pool bytes within sources, then average books and projects equally. Errors
subtract observations. Negative minus_hold favors the method on the maximum
absolute error across 4K, 16K, 64K, full and G64. Intervals resample paired
documents conditional on this trajectory and its overlapping weight means.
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
from .direct_262 import DIRECT_END, LONG_TARGETS, PILOTS, SAVES
from .direct_transfer import Panel
from .dose import extrapolate
from .doubling_262 import Metrics, Verification, _verify
from .horizon_262 import METRICS, _summary
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .train import DIRECT_65K

SIZE = "d2048"
ORIGINS = LONG_TARGETS[:-1]


@dataclass(frozen=True)
class Result:
    origin: int
    prefix: tuple[int, ...]
    target: int
    windows: dict[int, tuple[int, ...]]
    checkpoints: dict[int, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    forecast: dict[str, dict[str, Metrics]]
    verification: dict[str, Verification]


def _paths(step: int) -> list[str]:
    start = DIRECT_65K[SIZE][1]
    return [
        _checkpoint("grug/" + (PILOTS[SIZE] if t in SAVES[SIZE] else DIRECT_END), start + t) for t in WINDOWS[SIZE, step]
    ]


def _forecast(prefix: tuple[int, ...], target: int, draws: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    observed = np.stack([draws[t][:, :4] for t in prefix], axis=-1)
    fit = extrapolate(list(prefix), target, observed.reshape(-1, len(prefix)))
    predictions = {}
    for name, key in (("log", "log"), ("inverse_root", "power-0.5"), ("hold", "last")):
        levels = fit[key].reshape(observed.shape[:-1])
        predictions[name] = np.column_stack((levels, levels[:, 2] - levels[:, 3]))
    return predictions


def fit(
    root: Path, panels: dict[str, Panel], origin: int, *, verify: bool = False, exclude_overlap: str | None = None
) -> Result:
    """Fit three rolling weight means and optionally score only the next mean."""
    if origin not in ORIGINS or not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Select a direct continuation origin and a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires the cross panel")
    prefix = (origin // 4, origin // 2, origin)
    target = LONG_TARGETS[ORIGINS.index(origin) + 1]
    windows = {t: WINDOWS[SIZE, t] for t in ((*prefix, target) if verify else prefix)}
    checkpoints, documents, reference = {}, {}, {}
    manifests: dict[str, Endpoint] = {}
    draws: dict[str, dict[int, np.ndarray]] = {}
    for step in windows:
        scores: Scores = {}
        for tag, panel in panels.items():
            source = PANELS[tag][0]
            path = root / f"cg169-{tag}-{SIZE}-262x16dirmean-u{step}-a.jsonl"
            identity = _mean_id(path, _paths(step))
            if checkpoints.setdefault(step, identity) != identity:
                raise ValueError(f"Different mean manifests across domains at {step}")
            with path.open() as rows:
                for item in json.loads(next(rows))["temporal_sources"]:
                    endpoint = Endpoint(**item)
                    if manifests.setdefault(endpoint.path, endpoint) != endpoint:
                        raise ValueError(f"Changed checkpoint metadata across overlapping means in {path}")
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

        # Sorted document IDs and fixed source seeds pair steps. Keeping each
        # reduction separate makes prefix forecasts bitwise stable under --verify.
        for source, views in _samples(scores, ["book", "code"], list(METRICS[:3]), [scores]).items():
            views["G64"] = views["64k"] - views["full"]
            draws.setdefault(source, {})[step] = np.column_stack([views[m] for m in METRICS])

    forecast, verification = {}, {}
    for source, values in draws.items():
        predictions = _forecast(prefix, target, values)
        forecast[source] = {k: _summary(v) for k, v in predictions.items()}
        if verify:
            verification[source] = _verify(predictions, values[target])
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    return Result(
        origin, prefix, target, windows, checkpoints, hashes, documents, exclude_overlap, forecast, verification
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--origin", choices=ORIGINS, type=int, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.origin,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
