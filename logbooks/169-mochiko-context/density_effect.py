# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the return-density intervention at 64 direct 262K updates.

    uv run python -m logbooks.169-mochiko-context.density_effect \
        --panel cross --exclude-overlap --recipient d1536

Use --verify to read the requested width, including the d1024 calibration.
Repeat on --panel fresh without the exclusion. Raw and uniform four-save
means are separate comparisons. Primary multiplies d1024 effects by the
ratio of audited excess new-run starts per supervised token. Constant
copies d1024. Zero assumes no change. Errors are forecast minus observation.

Within each domain pool target bytes, then weight books and code equally.
Intervals resample paired documents, conditioning on runs and audit counts.
Usable requires return to beat both placebo and original in both domains on
the same draw. Each comparison requires at least .0005 lower full BPB,
strictly higher G64, and at most .0005 higher BPB at 4K, 16K and 64K.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import _check_corpus, _check_match, attention_settings, read_scores
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .contrast_effect import Joint
from .corpus import TOKENIZER_REVISION
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .horizon_262 import METRICS
from .long_books import HISTORY_GRID
from .matched_exposure import INHERITED
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .pool_effect import Forecast, Scores, _forecast
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import DENSITY_PILOTS, PILOT_WINDOW
from .train import DIRECT_65K

EXPOSURE = {"d1024": (116304 - 82499) / 268332492, "d1536": (112259 - 77861) / 268337711}
PROJECT_OVERLAP = "4effe6e318e38e99a0b887fa3b4e2bc4778ab41f23f64038cb39e5c03259d2a1"
PANELS_USED = ("cross", "fresh")
COMPARISONS = (("return", "placebo"), ("return", "original"), ("placebo", "original"))
METHODS = ("raw", "mean")
TARGET = PILOT_WINDOW[-1]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    mean_window: tuple[int, ...]
    exposure: dict[str, float]
    scale: float | None
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, dict[str, dict[str, Forecast]]]
    usable: dict[str, dict[str, Joint]]


def _scores(path: Path, panel: Panel, source: str, size: str, checkpoint: str) -> Scores:
    expected = source, size, checkpoint, panel.sha256, INHERITED
    with path.open() as rows:
        for row in map(json.loads, rows):
            identity = row["source"], row["size"], row["checkpoint"], row["dataset_hash"], attention_settings(row)
            if identity != expected or any(
                row.get(k) is not None for k in ("global_kv", "tail_slope", "query_gate_scale", "recent_beta")
            ):
                raise ValueError(f"Unexpected checkpoint, corpus or attention in {path}")
            if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                raise ValueError(f"Changed tokenizer in {path}")
    return read_scores(path)


def _read(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    reference: dict[str, Scores],
    exclude_overlap: str | None,
) -> tuple[dict[str, str], dict[str, dict[str, np.ndarray]]]:
    """Match views across arms and widths before exclusion and resampling."""
    checkpoints, files = {}, {}
    start = DIRECT_65K[size][1]
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        for arm in ("original", "return", "placebo"):
            label = "dir" if arm == "original" else arm
            pilot = PILOTS[size] if arm == "original" else DENSITY_PILOTS[size, arm]
            paths = [_checkpoint(f"grug/{pilot}", start + t) for t in PILOT_WINDOW]
            for method in METHODS:
                key = f"{method}_{arm}"
                suffix = "mean" if method == "mean" else ""
                path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}-u{TARGET}-a.jsonl"
                checkpoint = _mean_id(path, paths) if suffix else paths[-1]
                if checkpoints.setdefault(key, checkpoint) != checkpoint:
                    raise ValueError(f"Different checkpoint manifests across sources for {key}")
                data = _scores(path, panel, source, size, checkpoint)
                if tag not in reference:
                    _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                    reference[tag] = data
                else:
                    _check_match(reference[tag], data)
                    if any(row.n_tokens != reference[tag][k].n_tokens for k, row in data.items()):
                        raise ValueError(f"Changed target token counts in {path}")
                files.setdefault(key, {}).update(data)

    if exclude_overlap is not None:
        uids = [row.uid for row in reference["project262"].values() if row.condition == "full"]
        skip = overlapping_uid(panels["project262"].sha256, uids, exclude_overlap)
        if len(uids) == 1:
            raise ValueError("Exclusion would leave an empty project panel")
        files = {
            key: {k: r for k, r in rows.items() if (r.source, r.uid) != ("code", skip)} for key, rows in files.items()
        }
    # Identical sorted IDs and source-specific seeds pair the two widths even
    # when calibration runs before any recipient scores exist.
    samples = _samples(files["raw_original"], ["book", "code"], list(METRICS[:3]), list(files.values()))
    levels = {}
    for source, views in samples.items():
        views["G64"] = views["64k"] - views["full"]
        matrix = np.stack([views[k] for k in METRICS], axis=-1).swapaxes(0, 1)
        levels[source] = dict(zip(files, matrix, strict=True))
    return checkpoints, levels


def _passes(delta: np.ndarray) -> np.ndarray:
    by_cap = dict(zip(METRICS, delta.T, strict=True))
    passed = (by_cap["full"] <= -TOLERANCE) & (by_cap["G64"] > 0)
    for cap in ("4k", "16k", "64k"):
        passed &= by_cap[cap] <= TOLERANCE
    return passed


def _joint(passed: np.ndarray) -> Joint:
    return Joint(bool(passed[0]), float(passed[1:].mean()))


def compare(
    root: Path, panels: dict[str, Panel], recipient: str, *, verify: bool = False, exclude_overlap: str | None = None
) -> Result:
    """Measure d1024 or transfer its three paired contrasts to d1536."""
    if not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Select one complete book and code panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion is defined only for project262")
    if recipient not in EXPOSURE or (recipient == "d1024" and not verify):
        raise ValueError("Use --verify to measure d1024 or forecast d1536")
    scale = EXPOSURE[recipient] / EXPOSURE["d1024"] if recipient == "d1536" else None
    reference, checkpoints, levels = {}, {}, {}
    for size in ("d1024", "d1536") if scale is not None and verify else ("d1024",):
        checkpoints[size], levels[size] = _read(root, panels, size, reference, exclude_overlap)

    outcomes, usable = {}, {}
    for method in METHODS:
        masks: dict[str, list[np.ndarray]] = {}
        for source in ("book", "code", "book_code"):
            effects = outcomes.setdefault(source, {}).setdefault(method, {})
            for arm, comparator in COMPARISONS:
                changes = {
                    size: group[source][f"{method}_{arm}"] - group[source][f"{method}_{comparator}"]
                    for size, group in levels.items()
                }
                evidence, values = [], {}
                if scale is not None:
                    donor = changes["d1024"]
                    evidence.append((donor, scale))
                    values.update(primary=donor * scale, constant=donor, zero=np.zeros_like(donor))
                if verify:
                    values["actual"] = changes[recipient]
                summary = _forecast(METRICS, evidence, values.get("actual"))
                passes = {k: _passes(x) for k, x in values.items()}
                effects[f"{arm}_minus_{comparator}"] = replace(summary, joint={k: _joint(x) for k, x in passes.items()})
                if arm == "return" and source != "book_code":
                    for name, passed in passes.items():
                        masks.setdefault(name, []).append(passed)
        usable[method] = {name: _joint(np.logical_and.reduce(rows)) for name, rows in masks.items()}

    documents = {PANELS[tag][0]: sum(r.condition == "full" for r in rows.values()) for tag, rows in reference.items()}
    documents["code"] -= int(exclude_overlap is not None)
    return Result(
        recipient,
        TARGET,
        PILOT_WINDOW,
        EXPOSURE,
        scale,
        checkpoints,
        {k: p.sha256 for k, p in panels.items()},
        documents,
        exclude_overlap,
        outcomes,
        usable,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=EXPOSURE, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
