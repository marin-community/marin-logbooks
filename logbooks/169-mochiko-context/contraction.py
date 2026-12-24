# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Test how quickly different 65K handoffs converge during D2048 extension.

    uv run python -m logbooks.169-mochiko-context.contraction --panel fresh --origin 512 --target 1833

Use the last three four-save means from both trajectories. Fit one
bounded multiplicative factor per doubling of updates to the staged
minus direct residuals, sharing the factor across sources and all four
losses. G64 follows from the predicted 64K and full losses. Project from
the latest mean using the log-time centers of the averaging windows.
Only --verify reads the later staged mean. The direct target is known.

Re-estimate the factor and the forecasts on paired bootstrap draws.
Intervals describe sampling of documents conditional on training.
Error signs are prediction minus measurement. Negative minus_transfer
means less worst-case absolute error over all five metrics than carrying
the latest difference forward unchanged.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_262 import LONG_TARGETS
from .direct_transfer import Panel
from .doubling_262 import Metrics, Verification, _verify
from .horizon_262 import _summary
from .mean_horizon import _domains
from .recipe_262 import trajectories


@dataclass(frozen=True)
class Result:
    origin: int
    target: int
    windows: dict[int, tuple[int, ...]]
    checkpoints: dict[str, dict[int, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    doublings: float
    retention: Estimate
    projection: Estimate
    forecast: dict[str, dict[str, Metrics]]
    verification: dict[str, Verification]
    minus_transfer: dict[str, dict[str, Estimate]]


def retention(offsets: np.ndarray) -> np.ndarray:
    """Fit a least-squares multiplier for each draw of time by source by draw by metric."""
    # The final column is a contrast between two of the losses.
    early, late = offsets[:-1, ..., :-1], offsets[1:, ..., :-1]
    norm = np.sum(early * early, axis=(0, 1, 3))
    cross = np.sum(early * late, axis=(0, 1, 3))
    return np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0).clip(0, 1)


def fit(
    root: Path,
    panels: dict[str, Panel],
    origin: int,
    target: int,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Estimate handoff persistence and compare with fixed residual transfers."""
    if origin not in LONG_TARGETS[:-1] or target not in LONG_TARGETS or target <= origin:
        raise ValueError("Select a registered mean origin from 256 onward and a later target")
    prefix = (origin // 4, origin // 2, origin)
    steps = {"direct": (*prefix, target), "staged": (*prefix, target) if verify else prefix}
    data = trajectories(root, panels, steps, mean=True, exclude_overlap=exclude_overlap)

    def at(arm: str, step: int) -> np.ndarray:
        return np.stack([data.draws[source][arm][step] for source in ("book", "code")])

    offsets = np.stack([at("staged", t) - at("direct", t) for t in prefix])
    factor = retention(offsets)
    doublings = float(np.log2(data.windows[target]).mean() - np.log2(data.windows[origin]).mean())
    weight = factor**doublings
    direct = at("direct", target)
    projections = {
        "fitted": direct + weight[:, None] * offsets[-1],
        "inverse_root": direct + 2 ** (-doublings / 2) * offsets[-1],
        "transfer": direct + offsets[-1],
        "half_offset": direct + 0.5 * offsets[-1],
        "copy": direct,
        "hold": at("staged", origin),
    }
    predictions = {key: _domains(x) for key, x in projections.items()}
    forecast, verification, minus_transfer = {}, {}, {}
    for source in predictions["fitted"]:
        projected = {key: domains[source] for key, domains in predictions.items()}
        forecast[source] = {key: _summary(x) for key, x in projected.items()}
        if verify:
            actual = _domains(at("staged", target))[source]
            verification[source] = _verify(projected, actual)
            errors = {key: abs(x - actual).max(axis=1) for key, x in projected.items()}
            minus_transfer[source] = {key: _estimate(v - errors["transfer"]) for key, v in errors.items()}
    return Result(
        origin,
        target,
        data.windows,
        data.checkpoints,
        {tag: p.sha256 for tag, p in panels.items()},
        data.documents,
        exclude_overlap,
        doublings,
        _estimate(factor),
        _estimate(weight),
        forecast,
        verification,
        minus_transfer,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--origin", type=int, choices=LONG_TARGETS[:-1], required=True)
    parser.add_argument("--target", type=int, choices=LONG_TARGETS[1:], required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.origin,
        args.target,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
