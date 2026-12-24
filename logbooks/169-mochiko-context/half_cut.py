# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast replacing 65K by 128K chunks on every fourth 262K update.

    uv run python -m logbooks.169-mochiko-context.half_cut \
        --panel cross --recipient d1024 --exclude-overlap

Both controls are observed four-save means through the same update. Primary
scales the 65K-chunk minus ordinary change by 2/3, the ratio of causal pairs
removed from one intact row. Boundaries counts one cut instead of three.
Same copies the 65K-chunk change and zero holds ordinary. Gain scales each
source separately by its ordinary G128/G64 on each paired draw, clipped to
[0,1] or set to zero for nonpositive G64. Clip and fallback frequencies are
reported separately across all resamples. The actual fraction of removed
pairs depends on how documents are packed into each training row.

Only --verify opens the 128K-chunk scores. All changes subtract ordinary.
Worst penalty takes the largest loss increase or G64 decrease. The primary
decision requires at most .0005 BPB penalty in both sources separately.
Pool bytes within source, then average sources equally for book_code.
Errors subtract observations. Intervals resample documents within sources
and condition on the training runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .budget_decision import TOLERANCE
from .chunk_boundary import HALF_CUT_PILOTS, long_cut_saves
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_transfer import Panel
from .horizon_262 import METRICS, _summary
from .long_interleave import _inputs
from .mean_horizon import Comparison, Metrics, _compare, _domains
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .risk_interleave import PanelMeans
from .stop_262 import SIGNS
from .switch_transfer import Error, _errors
from .train import DIRECT_65K

RATIOS = {"primary": 2 / 3, "boundaries": 1 / 3, "same": 1.0, "zero": 0.0}


@dataclass(frozen=True)
class GainRatio:
    g128: Estimate
    g64: Estimate
    ratio: Estimate
    clipped: bool
    clipped_fraction: float
    nonpositive_g64: bool
    nonpositive_g64_fraction: float


@dataclass(frozen=True)
class Effect:
    levels: dict[str, Metrics]
    minus_full: Comparison
    worst_penalty: dict[str, Estimate]


@dataclass(frozen=True)
class Result:
    recipient: str
    origin: int
    target: int
    mean_window: tuple[int, ...]
    pilot: str
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    tolerance: float
    ratios: dict[str, float]
    gain: dict[str, GainRatio]
    forecast: dict[str, Effect]
    actual: Effect | None
    errors: dict[str, dict[str, Error]]


def _ratio(g128: np.ndarray, g64: np.ndarray) -> tuple[np.ndarray, GainRatio]:
    fallback = g64 <= 0
    ratio = np.divide(g128, g64, out=np.zeros_like(g64), where=~fallback)
    clipped = (ratio < 0) | (ratio > 1)
    ratio = np.clip(ratio, 0, 1)
    return ratio, GainRatio(
        _estimate(g128),
        _estimate(g64),
        _estimate(ratio),
        bool(clipped[0]),
        float(clipped[1:].mean()),
        bool(fallback[0]),
        float(fallback[1:].mean()),
    )


def _effect(levels: np.ndarray, full: np.ndarray) -> Effect:
    delta = levels - full
    worst = {k: (x * SIGNS).max(axis=1) for k, x in _domains(delta).items()}
    worst["both_sources"] = np.maximum(worst["book"], worst["code"])
    return Effect(
        {k: _summary(x) for k, x in _domains(levels).items()},
        _compare(delta),
        {k: _estimate(x) for k, x in worst.items()},
    )


def _g128(means: PanelMeans, tag: str) -> np.ndarray:
    # PanelMeans retains the unfiltered first arm. Apply its exact exclusion
    # before reusing its sorted, source-seeded draws for one additional cap.
    rows = means.reference[tag]
    if tag == "project262" and means.exclude_overlap is not None:
        skip = overlapping_uid(means.panels[tag].sha256, (r.uid for r in rows.values()), means.exclude_overlap)
        rows = {k: r for k, r in rows.items() if r.uid != skip}
    source = PANELS[tag][0]
    views = _samples(rows, [source], ["128k"], [rows])[source]
    return (views["128k"] - views["full"])[:, 0]


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Freeze forecasts from two endpoint means before reading any 128K-chunk scores."""
    if recipient not in HALF_CUT_PILOTS or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Use a registered width and one complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires project262")
    origin = DIRECT_65K[recipient][1]
    window = long_cut_saves(recipient)[-4:]
    target = window[-1]
    pilot = HALF_CUT_PILOTS[recipient]
    means = PanelMeans(root, panels, recipient, exclude_overlap)
    # long_interleave's previously held-out longthree endpoint is now a control.
    inputs = {k: (file, paths) for k, file, paths in _inputs(recipient, window, verify=True)}
    means.read("full", *inputs["fullmean"])
    means.read("three", *inputs["longmean"])

    tags = {PANELS[tag][0]: tag for tag in panels}
    book, code = tags["book"], tags["code"]
    if exclude_overlap is not None:
        code = "excluded_project262"

    def paired(arm: str) -> np.ndarray:
        return np.stack([means.draws[arm][book], means.draws[arm][code]])

    full, three = paired("full"), paired("three")
    ratios, gain = [], {}
    for i, source in enumerate(("book", "code")):
        ratio, gain[source] = _ratio(_g128(means, tags[source]), full[i, :, METRICS.index("G64")])
        ratios.append(ratio)
    change = three - full
    predictions = {key: full + r * change for key, r in RATIOS.items()}
    predictions["gain"] = full + np.stack(ratios)[..., None] * change
    forecast = {key: _effect(values, full) for key, values in predictions.items()}

    actual, errors = None, {}
    if verify:
        paths = [_checkpoint(f"grug/{pilot}", origin + t) for t in window]
        means.read("actual", f"262x16halfcut4mean-u{target}-a.jsonl", paths)
        observed = paired("actual")
        actual = _effect(observed, full)
        errors = _errors(predictions, observed, "primary")
    return Result(
        recipient,
        origin,
        target,
        window,
        pilot,
        means.checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        {"book": means.documents[book], "code": means.documents[code]},
        exclude_overlap,
        TOLERANCE,
        RATIOS,
        gain,
        forecast,
        actual,
        errors,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=HALF_CUT_PILOTS, required=True)
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
