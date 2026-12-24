# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare 8x and 16x long-document sampling across three paired direct 65K shuffles.

    uv run python -m logbooks.169-mochiko-context.shuffle_variation \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d1024 --targets 64 128

Pool target bytes per source. The primary book_code estimate weights sources
equally. Differences are 8x minus 16x. Choose 8x for lower full BPB if the
4K cost and G4 loss are each at most .0005.

Mean intervals and document SE resample documents conditional on the three
runs per arm. Seed SD uses the three observed points or paired contrasts.
Seed SE is that SD divided by sqrt(3). These seed estimates have only two
degrees of freedom. The two sources of uncertainty are reported separately.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import odds_transfer as odds
from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _check_match, _draws, _estimate, _select
from .direct_transfer import ATTENTION, DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .horizon import _chain
from .long_transfer import DEVELOPMENT_HASH, PARENTS
from .normalized_transfer import METRICS, RUNS

SEEDS = (65536, 65537, 65538)
WEIGHTS = (16, 8)
TARGETS = {"d768": odds.SAVES["d768"], "d1024": odds.SAVES["d1024"], "d1536": odds.TARGETS["d1536"]}
PILOTS = {(size, SEEDS[0], w): RUNS[size] if w == 16 else odds.PILOTS[size, w] for size in TARGETS for w in WEIGHTS} | {
    ("d768", 65537, 8): "cg169-d768-65k-x8-256-direct4k-growing-a67c0350",
    ("d768", 65538, 8): "cg169-d768-65k-x8-256-direct4k-growing-56414960",
    ("d768", 65537, 16): "cg169-d768-65k-x16-256-direct4k-growing-5c9011ed",
    ("d768", 65538, 16): "cg169-d768-65k-x16-256-direct4k-growing-7bdfe500",
    ("d1024", 65537, 8): "cg169-d1024-65k-x8-384-direct4k-growing-e143041f",
    ("d1024", 65538, 8): "cg169-d1024-65k-x8-384-direct4k-growing-aa13be90",
    ("d1024", 65537, 16): "cg169-d1024-65k-x16-384-direct4k-growing-566a3a62",
    ("d1024", 65538, 16): "cg169-d1024-65k-x16-384-direct4k-growing-283eb797",
    ("d1536", 65537, 8): "cg169-d1536-65k-x8-768-direct4k-growing-n4cp4-8bb8a118",
    ("d1536", 65538, 8): "cg169-d1536-65k-x8-768-direct4k-growing-n4cp4-611292e3",
    ("d1536", 65537, 16): "cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-e92ea023",
    ("d1536", 65538, 16): "cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-06371922",
}


@dataclass(frozen=True)
class Variation:
    by_seed: dict[int, float]
    mean: Estimate
    document_se: float
    seed_sd: float
    seed_se: float
    seed_range: tuple[float, float]


@dataclass(frozen=True)
class Result:
    panel: str
    domain: str
    recipient: str
    target: int
    native_16: dict[str, Variation]
    native_8: dict[str, Variation]
    delta_8_minus_16: dict[str, Variation]
    choice_by_seed: dict[int, int]
    choice_on_mean: int
    document_fraction_choosing_8: float


def _path(root: Path, tag: str, size: str, seed: int, weight: int, t: int) -> Path:
    path = odds._path(root, tag, size, weight, t)
    if seed == SEEDS[0]:
        return path
    return path.with_name(path.name.replace("gd4k-", f"gd4ks{seed}-"))


def _read(
    root: Path, panel: Panel, tag: str, sources: tuple[str, ...], size: str, steps: list[int]
) -> dict[tuple[str, int], np.ndarray]:
    columns = []
    for seed in SEEDS:
        for w in WEIGHTS:
            paths = [_path(root, tag, size, seed, w, t) for t in steps]
            run = _chain(paths, steps, PARENTS)
            if run.name != PILOTS[size, seed, w] or run.attention != ATTENTION or run.location[1] != "2026.12.23":
                raise ValueError(f"Unexpected pilot or attention for {size} seed {seed} {w}x in {tag}")
            columns.append(paths)

    base = None
    result = {}
    for t, paths in zip(steps, zip(*columns, strict=True), strict=True):
        files = [_select(path, ("4k",), sources) for path in paths]
        if base is None:
            base = files[0]
            if next(iter(base.values())).dataset_hash != panel.sha256:
                raise ValueError(f"Unexpected panel digest in {tag}")
            _check_corpus(panel.corpus, base, ("4k",), sources, 0)
        for scores in files:
            _check_match(base, scores)
            if any(row.n_tokens != base[k].n_tokens for k, row in scores.items()):
                raise ValueError(f"Changed target token counts in {tag}")
        for source in sources:
            rows = [row for (s, _, cap), row in sorted(base.items()) if s == source and cap == "4k"]
            # Repeat identical document draws at each checkpoint with a fixed six-file product.
            pairs = _draws(rows, files, RESAMPLES, SEED + (tag != "p65"))["micro"]
            short, full = pairs.reshape(len(pairs), len(SEEDS), len(WEIGHTS), 2).transpose(3, 0, 1, 2)
            result[source, t] = np.stack((short, full, short - full), axis=-1)
    return result


def draws(
    root: Path, development: Panel, books: Panel, code: Panel, recipient: str, *, targets: tuple[int, ...] = ()
) -> dict[tuple[str, str, int], np.ndarray]:
    """Index native scores by panel, domain and update. Axes are draw, seed, weight, metric.

    Draw zero is observed. Later rows pair the same documents across seeds,
    weights, updates and recipients. Other axes follow SEEDS, WEIGHTS and METRICS.
    """
    steps = sorted(targets or TARGETS[recipient])
    if len(set(steps)) != len(steps) or not set(steps) <= set(TARGETS[recipient]):
        raise ValueError("Use distinct registered targets for the requested width")
    panels = {
        "development": _read(root, development, "p65", DOMAINS, recipient, steps),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), recipient, steps),
            **_read(root, code, "project65", ("code",), recipient, steps),
        },
    }
    for curves in panels.values():
        for t in steps:
            curves["book_code", t] = (curves["book", t] + curves["code", t]) / 2
    return {(panel, source, t): y for panel, curves in panels.items() for (source, t), y in curves.items()}


def _variation(values: np.ndarray) -> dict[str, Variation]:
    result = {}
    for metric, samples in zip(METRICS, values.transpose(2, 0, 1), strict=True):
        point = samples[0]
        mean = samples.mean(axis=1)
        sd = float(point.std(ddof=1))
        result[metric] = Variation(
            dict(zip(SEEDS, point.tolist(), strict=True)),
            _estimate(mean),
            float(mean[1:].std(ddof=1)),
            sd,
            sd / len(SEEDS) ** 0.5,
            (float(point.min()), float(point.max())),
        )
    return result


def _choice(delta: np.ndarray) -> np.ndarray:
    return np.where(odds._eligible(delta) & (delta[:, 1] < 0), 8, 16)


def fit(
    root: Path, development: Panel, books: Panel, code: Panel, recipient: str, *, targets: tuple[int, ...] = ()
) -> Iterator[Result]:
    """Apply the odds-transfer decision rule to each paired seed and to the mean."""
    for (panel, domain, t), values in draws(root, development, books, code, recipient, targets=targets).items():
        control, treatment = values[:, :, 0], values[:, :, 1]
        delta = treatment - control
        choices = _choice(delta.mean(axis=1))
        yield Result(
            panel,
            domain,
            recipient,
            t,
            _variation(control),
            _variation(treatment),
            _variation(delta),
            dict(zip(SEEDS, _choice(delta[0]).tolist(), strict=True)),
            int(choices[0]),
            float(np.mean(choices[1:] == 8)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", required=True, choices=TARGETS)
    parser.add_argument("--targets", nargs="+", type=int, default=())
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        targets=tuple(args.targets),
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
