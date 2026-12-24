# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the effect of the 262K long pool after 64 updates.

    uv run python -m logbooks.169-mochiko-context.pool_effect \
        --panel cross --recipient d1536 --donors d768 d1024 --mean \
        --exposure d768 "$D768" --exposure d1024 "$D1024" --exposure d1536 "$D1536"

Each exposure is the fraction candidate.after_64k minus control.after_64k
from pool_audit for that width. The primary forecast averages donor effects
scaled separately by recipient / donor exposure. Constant averages the same
donors without scaling. Both assume fixed audit measurements.

Only --verify reads recipient scores. Omit --donors for the first measured
pilot. --mean adds four-save averages alongside raw endpoints. Effects are
pool minus direct, and errors are prediction minus observation. Positive
advantages favor the primary forecast on worst absolute error over all caps
and gains. Intervals resample paired documents within each source, weighting
books and code equally in book_code. A joint pass requires lower full BPB,
higher G64 and at most .0005 higher BPB at 4K, 64K and, where measured, 16K.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, Score, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .contrast_effect import Joint
from .corpus import TOKENIZER_REVISION
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_exposure import INHERITED
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import PILOT_WINDOW, POOL_PILOTS
from .train import DIRECT_65K

type Metrics = dict[str, Estimate]
type Scores = dict[Key, Score]
type Effects = dict[str, dict[str, np.ndarray]]
TARGET = PILOT_WINDOW[-1]


@dataclass(frozen=True)
class Forecast:
    prediction: dict[str, Metrics]
    actual: Metrics | None
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    advantage_over_zero: Estimate | None
    advantage_over_constant: Estimate | None
    joint: dict[str, Joint]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    donors: tuple[str, ...]
    exposure: dict[str, float]
    mean_window: tuple[int, ...]
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, dict[str, Forecast]]


def _read(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    methods: tuple[str, ...],
    caps: tuple[str, ...],
    reference: dict[str, Scores],
    exclude_overlap: str | None,
) -> tuple[dict[str, str], Effects]:
    """Match all widths and both arms to the same tokenized targets and pinned prompts."""
    checkpoints, scores = {}, {}
    start = DIRECT_65K[size][1]
    sources = []
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        sources.append(source)
        for arm, label, pilot in (("control", "dir", PILOTS[size]), ("pool", "pool", POOL_PILOTS[size])):
            paths = [_checkpoint(f"grug/{pilot}", start + t) for t in PILOT_WINDOW]
            for method in methods:
                key = f"{method}_{arm}"
                suffix = "mean" if method == "mean" else ""
                path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}-u{TARGET}-a.jsonl"
                checkpoint = _mean_id(path, paths) if suffix else paths[-1]
                if checkpoints.setdefault(key, checkpoint) != checkpoint:
                    raise ValueError("Different checkpoint manifests across sources")
                with path.open() as rows:
                    for row in map(json.loads, rows):
                        identity = (
                            row["source"],
                            row["size"],
                            row["checkpoint"],
                            row["dataset_hash"],
                            attention_settings(row),
                        )
                        if (
                            identity != (source, size, checkpoint, panel.sha256, INHERITED)
                            or row.get("global_kv") is not None
                        ):
                            raise ValueError(f"Unexpected model, corpus or attention in {path}")
                        if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                            raise ValueError(f"Unexpected tokenizer in {path}")
                data = read_scores(path)
                if tag not in reference:
                    _check_corpus(panel.corpus, data, caps, [source], 0)
                    reference[tag] = data
                else:
                    _check_match(reference[tag], data)
                    if any(row.n_tokens != reference[tag][k].n_tokens for k, row in data.items()):
                        raise ValueError(f"Changed tokenization in {path}")
                scores.setdefault(key, {}).update(data)

    if exclude_overlap:
        panel = panels["project262"]
        uid = overlapping_uid(panel.sha256, (row.uid for row in reference["project262"].values()), exclude_overlap)
        scores = {
            arm: {key: row for key, row in data.items() if (row.source, row.uid) != ("code", uid)}
            for arm, data in scores.items()
        }
    # Each width gets the same source-specific draws and sorted document IDs.
    samples = _samples(scores["raw_control"], sources, list(caps[:-1]), list(scores.values()))
    effects = {}
    for source, views in samples.items():
        views["G4"] = views["4k"] - views["full"]
        views["G64"] = views["64k"] - views["full"]
        values = np.stack([views[k] for k in (*caps, "G4", "G64")], axis=-1)
        levels = dict(zip(scores, values.swapaxes(0, 1), strict=True))
        effects[source] = {m: levels[f"{m}_pool"] - levels[f"{m}_control"] for m in methods}
    return checkpoints, effects


def _forecast(
    metrics: tuple[str, ...], donors: Sequence[tuple[np.ndarray, float | np.ndarray]], actual: np.ndarray | None
) -> Forecast:
    def summarize(values: np.ndarray) -> Metrics:
        return {key: _estimate(x) for key, x in zip(metrics, values.T, strict=True)}

    def joint(values: np.ndarray) -> Joint:
        delta = dict(zip(metrics, values.T, strict=True))
        passed = (delta["full"] < 0) & (delta["G64"] > 0)
        for cap in ("4k", "16k", "64k"):
            if cap in delta:
                passed &= delta[cap] <= TOLERANCE
        return Joint(bool(passed[0]), float(passed[1:].mean()))

    predictions = {}
    if donors:
        predictions["primary"] = np.mean([effect * ratio for effect, ratio in donors], axis=0)
        predictions["constant"] = np.mean([effect for effect, _ in donors], axis=0)
        predictions["zero"] = np.zeros_like(predictions["primary"])
    passes = {k: joint(x) for k, x in predictions.items()}
    if actual is not None:
        passes["actual"] = joint(actual)
    errors = {} if actual is None else {k: x - actual for k, x in predictions.items()}
    worst = {k: abs(x).max(axis=1) for k, x in errors.items()}
    return Forecast(
        {k: summarize(x) for k, x in predictions.items()},
        summarize(actual) if actual is not None else None,
        {k: summarize(x) for k, x in errors.items()},
        {k: _estimate(x) for k, x in worst.items()},
        _estimate(worst["zero"] - worst["primary"]) if worst else None,
        _estimate(worst["constant"] - worst["primary"]) if worst else None,
        passes,
    )


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    exposure: dict[str, float],
    *,
    donors: tuple[str, ...] = (),
    mean: bool = False,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Predict pool-minus-control effects from explicitly selected lower widths."""
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select one complete panel")
    if exclude_overlap is not None and ("project262" not in panels or not exclude_overlap):
        raise ValueError("Supply the project262 document digest to exclude")
    if recipient not in POOL_PILOTS or not set(donors) <= POOL_PILOTS.keys():
        raise ValueError("Use registered pool pilots")
    if len(donors) != len(set(donors)) or any(int(d[1:]) >= int(recipient[1:]) for d in donors):
        raise ValueError("Choose distinct donors smaller than the recipient")
    if not donors and not verify:
        raise ValueError("Supply donors to forecast or use --verify to measure the first pilot")
    if exposure.keys() != {*donors, recipient} or not all(0 < value <= 1 for value in exposure.values()):
        raise ValueError("Supply one positive fractional exposure increase per donor and recipient")

    methods = ("raw", "mean") if mean else ("raw",)
    caps = DEFAULT_CAPS if "b262" in panels else HISTORY_GRID
    reference, checkpoints, draws = {}, {}, {}
    for size in (*donors, recipient) if verify else donors:
        checkpoints[size], draws[size] = _read(root, panels, size, methods, caps, reference, exclude_overlap)
    outcomes = {}
    for source in next(iter(draws.values())):
        outcomes[source] = {}
        for method in methods:
            evidence = [(draws[d][source][method], exposure[recipient] / exposure[d]) for d in donors]
            actual = draws[recipient][source][method] if verify else None
            outcomes[source][method] = _forecast((*caps, "G4", "G64"), evidence, actual)
    hashes = {tag: panel.sha256 for tag, panel in panels.items()}
    documents = {
        PANELS[tag][0]: sum(row.condition == "full" for row in rows.values()) for tag, rows in reference.items()
    }
    if exclude_overlap:
        documents["code"] -= 1
    return Result(
        recipient,
        TARGET,
        donors,
        exposure,
        PILOT_WINDOW if mean else (),
        checkpoints,
        hashes,
        documents,
        exclude_overlap,
        outcomes,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=POOL_PILOTS, required=True)
    parser.add_argument("--donors", choices=POOL_PILOTS, nargs="+", default=())
    parser.add_argument("--exposure", nargs=2, action="append", metavar=("WIDTH", "DELTA"), required=True)
    parser.add_argument("--mean", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--exclude-overlap", help="Exclude an audited project262 digest after checking the full panel.")
    args = parser.parse_args()
    exposure = {size: float(value) for size, value in args.exposure}
    if len(exposure) != len(args.exposure):
        parser.error("Specify each --exposure width only once")
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        exposure,
        donors=tuple(args.donors),
        mean=args.mean,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
