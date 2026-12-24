# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Forecast four-save averaging at the direct 262K endpoint on 96 books and 63 projects.

    uv run python -m logbooks.169-mochiko-context.mean_horizon --recipient d2048

Each forecast conditions on the four final raw scores. Local subtracts the
last score from their mean. Transfer adds the nearest smaller width's measured
weight-mean score minus its mean raw score. Raw copies the entire donor change.
Zero keeps the last score. Only --verify reads the recipient weight mean.

Deltas subtract the named reference. Errors subtract observations. Negative
primary-minus-method errors favor transfer (local for d768) on the maximum
absolute error across 4K, 16K, 64K, full and G64. Noninferiority permits .0005
BPB higher loss or lower G64. Improvement also requires lower full and higher
G64. Each source pools bytes and book_code averages sources equally. Both
sources must pass on the same draw for both_sources. Intervals resample
paired documents conditional on these runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_match, _estimate, read_scores
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .contrast_effect import Joint
from .direct_transfer import Panel
from .horizon_262 import GRID, METRICS, _read, _summary
from .mean_262 import _mean_path
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS
from .stop_262 import SIGNS

WINDOWS = {size: grid[-4:] for size, grid in GRID.items()}
DONORS = {"d1024": "d768", "d1536": "d1024", "d2048": "d1536"}
type Metrics = dict[str, Estimate]


@dataclass(frozen=True)
class Comparison:
    delta: dict[str, Metrics]
    noninferior: dict[str, Joint]
    improved: dict[str, Joint]


@dataclass(frozen=True)
class Change:
    minus_last: Comparison
    minus_parent: Comparison


@dataclass(frozen=True)
class Errors:
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    primary_minus_method_max_error: dict[str, Estimate]
    local_minus_control_max_error: dict[str, Estimate]


@dataclass(frozen=True)
class Result:
    recipient: str
    donor: str | None
    windows: dict[str, tuple[int, ...]]
    mean_ids: dict[str, str]
    panels: dict[str, str]
    exclude_overlap: str | None
    tolerance: float
    primary: str
    last_minus_parent: Comparison
    forecast: dict[str, Change]
    actual: Change | None
    errors: dict[str, Errors]


def _mean(root: Path, tag: str, size: str, exclude_overlap: str | None, identities: dict[str, str]) -> np.ndarray:
    # _read has pinned every raw path, corpus and prompt, including DIRECT_END.
    # Bind the ordered mean manifests to those same paths and match all six caps.
    raw = [root / f"cg169-{tag}-{size}-262x16dir-u{t}-a.jsonl" for t in WINDOWS[size]]
    path = _mean_path(raw)
    with path.open() as stream:
        for row in map(json.loads, stream):
            if identities.setdefault(size, row["checkpoint"]) != row["checkpoint"]:
                raise ValueError(f"Different mean manifests across panels for {size}")
            if any(row.get(k) is not None for k in ("global_kv", "tail_slope", "query_gate_scale", "recent_beta")):
                raise ValueError(f"Unexpected attention in {path}")
    last, scores = read_scores(raw[-1]), read_scores(path)
    _check_match(last, scores)
    if any(row.n_tokens != last[k].n_tokens for k, row in scores.items()):
        raise ValueError(f"Changed target token counts in {path}")
    if exclude_overlap is not None and tag == "project262":
        digest = next(iter(scores.values())).dataset_hash
        skip = overlapping_uid(digest, (s.uid for s in scores.values()), exclude_overlap)
        scores = {k: s for k, s in scores.items() if s.uid != skip}

    # _samples sorts IDs and seeds draws by source, as in horizon_262._read.
    source = PANELS[tag][0]
    views = _samples(scores, [source], list(METRICS[:3]), [scores])[source]
    views["G64"] = views["64k"] - views["full"]
    return np.column_stack([views[k] for k in METRICS])


def _domains(values: np.ndarray) -> dict[str, np.ndarray]:
    book, code = values
    return {"book": book, "code": code, "book_code": (book + code) / 2}


def _joint(passed: np.ndarray) -> dict[str, Joint]:
    book, code, pooled = passed
    checks = {"book": book, "code": code, "book_code": pooled, "both_sources": book & code}
    return {k: Joint(bool(x[0]), float(x[1:].mean())) for k, x in checks.items()}


def _compare(delta: np.ndarray) -> Comparison:
    domains = _domains(delta)
    penalty = np.stack(list(domains.values())) * SIGNS
    noninferior = (penalty <= TOLERANCE).all(axis=-1)
    improved = noninferior & (penalty[..., METRICS.index("full")] < 0) & (penalty[..., METRICS.index("G64")] < 0)
    return Comparison({k: _summary(x) for k, x in domains.items()}, _joint(noninferior), _joint(improved))


def _errors(predictions: dict[str, np.ndarray], actual: np.ndarray, primary: str) -> dict[str, Errors]:
    errors = {k: _domains(v - actual) for k, v in predictions.items()}
    result = {}
    for source in _domains(actual):
        worst = {k: abs(v[source]).max(axis=1) for k, v in errors.items()}
        result[source] = Errors(
            {k: _summary(v[source]) for k, v in errors.items()},
            {k: _estimate(x) for k, x in worst.items()},
            {k: _estimate(worst[primary] - x) for k, x in worst.items() if k != primary},
            {k: _estimate(worst["local"] - x) for k, x in worst.items() if k in ("zero", "raw")},
        )
    return result


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Use the recipient's raw trajectory and the nearest smaller width's measured smoothing residual."""
    tags = GROUPS["cross"]
    if panels.keys() != set(tags) or recipient not in WINDOWS:
        raise ValueError("Use both cross panels and a registered direct recipient")
    donor = DONORS.get(recipient)
    windows = {recipient: WINDOWS[recipient]}
    if donor:
        windows[donor] = WINDOWS[donor]
    keys = [(recipient, 0)] + [(size, t) for size, window in windows.items() for t in window]
    # Keep this matrix independent of verification, including its reduction order.
    raw = np.stack([_read(root, tag, panels[tag], keys, [], exclude_overlap=exclude_overlap) for tag in tags])
    identities = {}

    def mean(size: str) -> np.ndarray:
        return np.stack([_mean(root, tag, size, exclude_overlap, identities) for tag in tags])

    end = 1 + len(windows[recipient])
    parent, saves = raw[:, 0], raw[:, 1:end]
    last = saves[:, -1]
    drift = last - parent
    local = saves.mean(axis=1) - last
    predictions = {"zero": np.zeros_like(local), "local": local}
    primary = "local"
    if donor:
        donor_raw, donor_mean = raw[:, end:], mean(donor)
        predictions["raw"] = donor_mean - donor_raw[:, -1]
        predictions["transfer"] = local + (donor_mean - donor_raw.mean(axis=1))
        primary = "transfer"

    forecast = {k: Change(_compare(x), _compare(drift + x)) for k, x in predictions.items()}
    actual, errors = None, {}
    if verify:
        averaged = mean(recipient)
        actual = Change(_compare(averaged - last), _compare(averaged - parent))
        errors = _errors(predictions, averaged - last, primary)
    return Result(
        recipient,
        donor,
        windows,
        identities,
        {tag: panel.sha256 for tag, panel in panels.items()},
        exclude_overlap,
        TOLERANCE,
        primary,
        forecast["zero"].minus_parent,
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
    parser.add_argument("--recipient", choices=WINDOWS, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--exclude-overlap", help="Digest of one matching project262 example to omit after validation")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.recipient,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
