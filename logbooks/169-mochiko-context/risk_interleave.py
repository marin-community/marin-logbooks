# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Choose one cut period per width using both complete panels and forecast its cost.

    uv run python -m logbooks.169-mochiko-context.risk_interleave \
        --recipient d1024 --exclude-overlap

Compare the last four-save means at the long_interleave endpoint. Use the
worst observed three-in-four cost across four unpooled sources and all
five metrics. Every kth update starting with the first uses 65K chunks.
Primary scales three-in-four minus full-history BPB by the ratio of actual
cut counts. Sqrt uses its square root. Zero predicts the full-history level.
Only --verify reads the selected period. The optional project exclusion
keeps the period chosen on the complete data.

Within each panel pool bytes per source and weight sources equally. Intervals
pair documents conditional on the selected schedule and existing training
runs. Both panels inform selection, so only the new treatment is held out.
Noninferior permits at most .0005 higher BPB or lower G64 at every cap.
Errors subtract observations. Timing uses linear interpolation between two
measured costs and assumes equal overhead and constant marginal savings.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .analysis import _check_corpus, _check_match
from .chunk_boundary import ADAPTIVE_PILOTS, LONG_CUT_PILOTS, long_cut_saves
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_transfer import Panel
from .horizon_262 import METRICS, _summary
from .long_books import HISTORY_GRID
from .long_interleave import PERIOD, Estimate, _inputs
from .mean_horizon import _compare, _domains
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .stop_262 import SIGNS
from .switch_transfer import Error, _errors
from .train import DIRECT_65K

GUARD = 0.00035


@dataclass(frozen=True)
class Timing:
    predicted: float
    saved: float
    fraction_saved: float
    speedup: float


@dataclass(frozen=True)
class Outcome:
    three: Estimate
    forecast: dict[str, Estimate]
    actual: Estimate | None
    errors: dict[str, dict[str, Error]]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    mean_window: tuple[int, ...]
    guard: float
    guard_costs: dict[str, dict[str, float]]
    max_guard_cost: float
    period: int
    pilot: str
    cuts: int
    three_cuts: int
    cuts_in_mean: tuple[int, ...]
    ratio: float
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    outcomes: dict[str, Outcome]
    timings: dict[str, Timing]


def _cuts(target: int, period: int) -> int:
    return (target + period - 1) // period


def timing(target: int, period: int, full: float, three: float) -> Timing:
    """Forecast elapsed time or accelerator hours from matching full and three-in-four runs."""
    if target <= 0 or period not in range(5, 11) or not all(math.isfinite(v) and v > 0 for v in (full, three)):
        raise ValueError("Use a positive horizon, period 5 to 10, and two finite positive costs in the same units")
    saved = (full - three) * (_cuts(target, period) / _cuts(target, PERIOD))
    return Timing(full - saved, saved, saved / full, full / (full - saved))


def _outcome(draws: dict[str, np.ndarray], ratio: float) -> Outcome:
    full = draws["full"]
    change = draws["three"] - full
    predictions = {"primary": full + ratio * change, "sqrt": full + math.sqrt(ratio) * change, "zero": full}
    actual = draws.get("actual")

    def report(levels: np.ndarray) -> Estimate:
        return Estimate({k: _summary(x) for k, x in _domains(levels).items()}, _compare(levels - full))

    return Outcome(
        report(draws["three"]),
        {k: report(v) for k, v in predictions.items()},
        report(actual) if actual is not None else None,
        _errors(predictions, actual, "primary") if actual is not None else {},
    )


def _draws(source: str, data: Scores) -> np.ndarray:
    views = _samples(data, [source], list(METRICS[:3]), [data])[source]
    views["G64"] = views["64k"] - views["full"]
    return np.column_stack([views[m] for m in METRICS])


@dataclass
class PanelMeans:
    """Validate each temporal manifest and match its scored targets to the first arm."""

    root: Path
    panels: dict[str, Panel]
    recipient: str
    exclude_overlap: str | None
    reference: dict[str, Scores] = field(default_factory=dict, init=False)
    checkpoints: dict[str, str] = field(default_factory=dict, init=False)
    documents: dict[str, int] = field(default_factory=dict, init=False)
    draws: dict[str, dict[str, np.ndarray]] = field(default_factory=dict, init=False)

    def read(self, arm: str, filename: str, paths: list[str]) -> None:
        self.draws[arm] = {}
        for tag, panel in self.panels.items():
            source = PANELS[tag][0]
            path = self.root / f"cg169-{tag}-{self.recipient}-{filename}"
            identity = _mean_id(path, paths)
            if self.checkpoints.setdefault(arm, identity) != identity:
                raise ValueError(f"Different {arm} manifests across panels")
            data = _scores(path, panel, source, self.recipient, identity)
            if tag not in self.reference:
                _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                self.reference[tag] = data
            else:
                _check_match(self.reference[tag], data)
                if any(row.n_tokens != self.reference[tag][key].n_tokens for key, row in data.items()):
                    raise ValueError(f"Changed target token counts in {path}")
            self.documents[tag] = sum(row.condition == "full" for row in data.values())
            self.draws[arm][tag] = _draws(source, data)
            if tag == "project262" and self.exclude_overlap is not None:
                skip = overlapping_uid(panel.sha256, (row.uid for row in data.values()), self.exclude_overlap)
                kept = {key: row for key, row in data.items() if row.uid != skip}
                if not kept:
                    raise ValueError("Exclusion would leave an empty project panel")
                self.documents["excluded_project262"] = self.documents[tag] - 1
                self.draws[arm]["excluded_project262"] = _draws(source, kept)


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
    wall: tuple[float, float] | None = None,
    gpu_hours: tuple[float, float] | None = None,
) -> Result:
    """Lock the period on both unfiltered panels, then optionally verify that treatment."""
    tags = [tag for group in PANELS_USED for tag in GROUPS[group]]
    if panels.keys() != set(tags) or recipient not in LONG_CUT_PILOTS:
        raise ValueError("Supply both complete cross and fresh panels and a registered width")
    window = long_cut_saves(recipient)[-4:]
    target = window[-1]
    means = PanelMeans(root, panels, recipient, exclude_overlap)
    draws = means.draws

    # Only the two previously measured endpoint means enter period selection.
    controls = {"fullmean": "full", "longmean": "three"}
    for key, filename, paths in _inputs(recipient, window, verify=True):
        if key in controls:
            means.read(controls[key], filename, paths)
    costs = {}
    for tag in tags:
        signed = (draws["three"][tag][0] - draws["full"][tag][0]) * SIGNS
        costs[tag] = dict(zip(METRICS, signed.tolist(), strict=True))
    worst = max(0.0, max(max(x.values()) for x in costs.values()))
    period = max(5, min(10, math.ceil(PERIOD * worst / GUARD)))
    pilot = ADAPTIVE_PILOTS[recipient, period]
    cuts, three_cuts = _cuts(target, period), _cuts(target, PERIOD)
    ratio = cuts / three_cuts
    if verify:
        paths = [_checkpoint(f"grug/{pilot}", DIRECT_65K[recipient][1] + t) for t in window]
        means.read("actual", f"262x16longcut{period}mean-u{target}-a.jsonl", paths)

    groups = {g: GROUPS[g] for g in PANELS_USED}
    if exclude_overlap is not None:
        groups["cross_excluded"] = ("crossbooks262", "excluded_project262")
    outcomes = {
        g: _outcome({arm: np.stack([d[book], d[code]]) for arm, d in draws.items()}, ratio)
        for g, (book, code) in groups.items()
    }
    timings = {
        name: timing(target, period, *pair)
        for name, pair in (("wall", wall), ("gpu_hours", gpu_hours))
        if pair is not None
    }
    return Result(
        recipient,
        target,
        window,
        GUARD,
        costs,
        worst,
        period,
        pilot,
        cuts,
        three_cuts,
        tuple(t for t in window if (t - 1) % period == 0),
        ratio,
        means.checkpoints,
        {tag: p.sha256 for tag, p in panels.items()},
        means.documents,
        exclude_overlap,
        outcomes,
        timings,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=LONG_CUT_PILOTS, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--wall", nargs=2, type=float, metavar=("FULL", "THREE"))
    parser.add_argument("--gpu-hours", nargs=2, type=float, metavar=("FULL", "THREE"))
    args = parser.parse_args()
    panels = {tag: p for group in PANELS_USED for tag, p in panel_paths(args.corpus_dir, group).items()}
    result = fit(
        args.root,
        panels,
        args.recipient,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
        wall=args.wall,
        gpu_hours=args.gpu_hours,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
