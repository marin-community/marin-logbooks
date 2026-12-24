# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict the full-duration D1024 six-in-seven effect on new training shuffles.

    uv run python -m logbooks.169-mochiko-context.repeat_interleave --exclude-overlap

Use --verify 262145 or --verify 262145 262146 to read only the named
replications. Full and cut use the same data seed and ordinary attention at
evaluation. Estimate the effect on the four-save mean in each pair. Copy
the original paired effect, with zero change as the baseline. Sample
documents jointly within each panel across seeds and settings. The intervals
condition on those training runs. A repeat passes only when every metric
on both sources is within the allowance on both unfiltered panels.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunk_boundary import long_cut_saves
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_transfer import Panel
from .mean_horizon import Comparison, _compare
from .repeat_262 import GROUPS, _checkpoint
from .repeat_pilots import ORIGINAL_SEED, REPEAT_SEEDS, interleave_pilot
from .risk_interleave import PanelMeans
from .switch_transfer import Error, _errors
from .train import DIRECT_65K

SIZE = "d1024"
WINDOW = long_cut_saves(SIZE)[-4:]


@dataclass(frozen=True)
class Verification:
    panels: dict[str, Comparison]
    errors: dict[str, dict[str, dict[str, Error]]]
    passed: bool


@dataclass(frozen=True)
class Result:
    window: tuple[int, ...]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    checkpoints: dict[str, str]
    forecast: dict[str, Comparison]
    verified: dict[int, Verification]
    repeat_mean: Verification | None
    both_repeats_pass: bool | None


def _read(means: PanelMeans, seed: int) -> dict[str, np.ndarray]:
    groups = {group: GROUPS[group] for group in PANELS_USED}
    if means.exclude_overlap is not None:
        groups["cross_excluded"] = ("crossbooks262", "excluded_project262")
    runs = {}
    for arm, stem in (("full", "dir"), ("cut7", "longcut7")):
        pilot = interleave_pilot(seed, arm)
        paths = [_checkpoint(f"grug/{pilot}", DIRECT_65K[SIZE][1] + t) for t in WINDOW]
        label = stem if seed == ORIGINAL_SEED else f"{stem}s{seed}"
        means.read(label, f"262x16{label}mean-u{WINDOW[-1]}-a.jsonl", paths)
        runs[arm] = means.draws[label]
    return {key: np.stack([runs["cut7"][tag] - runs["full"][tag] for tag in tags]) for key, tags in groups.items()}


def _verify(predicted: dict[str, np.ndarray], actual: dict[str, np.ndarray]) -> Verification:
    panels = {k: _compare(x) for k, x in actual.items()}
    errors = {k: _errors({"original": predicted[k], "zero": np.zeros_like(x)}, x, "original") for k, x in actual.items()}
    passed = all(panels[k].noninferior["both_sources"].passed for k in PANELS_USED)
    return Verification(panels, errors, passed)


def fit(
    root: Path, panels: dict[str, Panel], verify: tuple[int, ...] = (), *, exclude_overlap: str | None = None
) -> Result:
    """Forecast from a single fixed seed and evaluate only requested repeat pairs."""
    if panels.keys() != {tag for g in PANELS_USED for tag in GROUPS[g]}:
        raise ValueError("Supply both complete panels")
    if not set(verify) <= set(REPEAT_SEEDS) or len(set(verify)) != len(verify):
        raise ValueError("Specify distinct registered repeat seeds")
    means = PanelMeans(root, panels, SIZE, exclude_overlap)
    prior = _read(means, ORIGINAL_SEED)
    repeats = {seed: _read(means, seed) for seed in verify}
    checked = {seed: _verify(prior, data) for seed, data in repeats.items()}
    mean, passed = None, None
    if len(verify) == len(REPEAT_SEEDS):
        average = {k: np.mean([data[k] for data in repeats.values()], axis=0) for k in prior}
        mean = _verify(prior, average)
        passed = all(r.passed for r in checked.values())
    return Result(
        WINDOW,
        {tag: p.sha256 for tag, p in panels.items()},
        means.documents,
        exclude_overlap,
        means.checkpoints,
        {k: _compare(x) for k, x in prior.items()},
        checked,
        mean,
        passed,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", nargs="+", type=int, choices=REPEAT_SEEDS, default=())
    args = parser.parse_args()
    panels = {tag: p for group in PANELS_USED for tag, p in panel_paths(args.corpus_dir, group).items()}
    result = fit(args.root, panels, tuple(args.verify), exclude_overlap=args.exclude_overlap)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
