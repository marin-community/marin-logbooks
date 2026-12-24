# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Transfer a global query slope above 64K on direct terminal four-save means.

Fit full BPB changes relative to native B=.20 on all smaller widths' cross
panels. For x=(B-.20)/.04 the quadratic through the three measured nodes has
zero intercept. Select the lowest equal-domain node improving or matching both
domains, reverting to native on ties. Only --verify opens recipient files.
--panel fresh tests the same choice on independent documents. --exclude-overlap
always applies to cross, including its use for selection on the fresh run.

Positive delta G64 favors the new slope. Errors are forecast minus measured.
Intervals resample documents jointly across slopes and widths, with separate
draws on fresh. The verified selected effect conditions on the frozen choice.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import (
    RESAMPLES,
    SEED,
    Estimate,
    Key,
    Score,
    _check_corpus,
    _check_match,
    _draws,
    _estimate,
    attention_settings,
    read_scores,
)
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .long_books import HISTORY_GRID
from .matched_exposure import INHERITED
from .mean_ladder import _paths
from .mean_transfer import _mean_id
from .native import QueryTail
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS
from .temporal_mean import GROWING, TAIL_SLOPES

SLOPES = (GROWING.alpha, *TAIL_SLOPES)
PROTECTED = HISTORY_GRID[:4]
METRICS = ("128k", "full", "G64")
type Effects = dict[str, dict[float, dict[str, Estimate]]]


@dataclass(frozen=True)
class Scores:
    rows: dict[Key, Score]
    lengths: dict[Key, tuple[int, int]]
    first_bits: dict[Key, float]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    donors: tuple[str, ...]
    panels: dict[str, str]
    exclude_overlap: str | None
    documents: dict[str, int]
    checkpoints: dict[str, str]
    protected_max_abs_bits: dict[str, dict[str, float]]
    forecast: dict[str, Effects]
    full_quadratic: dict[str, dict[str, Estimate]]
    selected: float | None
    bootstrap_selection: dict[float, float]
    observed: Effects | None
    error: dict[str, Effects]
    max_abs_full_error: dict[str, dict[str, Estimate]]


def _scores(path: Path, size: str, panel: Panel, source: str, slope: float) -> Scores:
    anchor = (1 + GROWING.alpha * math.log(65536 / GROWING.n_floor)) ** GROWING.power
    tail = {} if slope == GROWING.alpha else QueryTail(slope, anchor, 65536).metadata()
    settings = (*INHERITED[:-1], tail.pop("adapter_sha256", None))
    data = read_scores(path)
    lengths, first = {}, {}
    with path.open() as rows:
        for row in map(json.loads, rows):
            actual = {k: v for k, v in row.items() if k.startswith("tail_")}
            if (
                (row["size"], row["dataset_hash"], row["source"]) != (size, panel.sha256, source)
                or attention_settings(row) != settings
                or actual != tail
                or any(row.get(k) is not None for k in ("global_kv", "query_gate_scale", "recent_beta", "induction_lag"))
            ):
                raise ValueError(f"Unexpected model, panel or query tail in {path}")
            cap = row["condition"]
            key = source, row["uid"], cap
            limit = 262144 if cap == "full" else int(cap[:-1]) * 1024
            prompt = row["prompt_tokens"]
            if prompt < 1 or prompt + row["n_tokens"] - 1 > limit or not 0 <= row["first_bits"] <= row["bits"]:
                raise ValueError(f"Invalid visible keys or first-token loss for {key} in {path}")
            lengths[key] = prompt, row["n_tokens"]
            first[key] = row["first_bits"]
    if data.keys() != {(s, uid, cap) for s, uid, _ in data for cap in HISTORY_GRID}:
        raise ValueError(f"Expected six views per document in {path}")
    return Scores(data, lengths, first)


def _protected(native: Scores, tail: Scores, path: Path) -> dict[str, float]:
    # Aggregate archives retain both the entire target sum and the first token.
    differences = dict.fromkeys(PROTECTED, 0.0)
    for key, row in native.rows.items():
        if row.condition in differences:
            differences[row.condition] = max(
                differences[row.condition],
                abs(row.bits - tail.rows[key].bits),
                abs(native.first_bits[key] - tail.first_bits[key]),
            )
    if any(differences.values()):
        raise ValueError(f"Protected losses changed in {path}, maximum absolute bits by cap {differences}")
    return differences


def _domains(array: np.ndarray) -> dict[str, np.ndarray]:
    return {"book": array[0], "code": array[1], "book_code": array.mean(axis=0)}


def _summary(array: np.ndarray) -> Effects:
    return {
        source: {
            slope: {name: _estimate(x[:, i, j]) for j, name in enumerate(METRICS)} for i, slope in enumerate(SLOPES)
        }
        for source, x in _domains(array).items()
    }


def _selection(delta: np.ndarray) -> tuple[dict[str, dict[str, Estimate]], np.ndarray]:
    # Use the exact interpolating nodes to avoid roundoff in the source veto.
    full = delta[..., METRICS.index("full")]
    coefficients = {
        source: {
            "linear": _estimate((x[:, 2] - x[:, 1]) / 2),
            "quadratic": _estimate((x[:, 2] + x[:, 1]) / 2),
        }
        for source, x in _domains(full).items()
    }
    losses = np.where(np.all(full <= 0, axis=0), full.mean(axis=0), np.inf)
    unique = (losses == losses.min(axis=1, keepdims=True)).sum(axis=1) == 1
    indices = np.where(unique, losses.argmin(axis=1), 0)
    return coefficients, np.asarray(SLOPES)[indices]


def fit(
    root: Path,
    cross: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    fresh: dict[str, Panel] | None = None,
    exclude_overlap: str | None = None,
) -> Result:
    """Fit only on smaller widths in cross. D768 supports descriptive verification."""
    if cross.keys() != set(GROUPS["cross"]) or (fresh is not None and fresh.keys() != set(GROUPS["fresh"])):
        raise ValueError("Supply both sources from each named panel")
    donors = tuple(size for size in BUDGETS if BUDGETS[size] < BUDGETS[recipient])
    if not donors and not verify:
        raise ValueError("Use --verify for the smallest width, which has no donors")
    panels, documents, checkpoints, parity = {}, {}, {}, {}
    references: dict[str, Scores] = {}

    def read(size: str, group: dict[str, Panel]) -> np.ndarray:
        target = BUDGETS[size]
        paths = _paths(size, target)
        sources = {}
        for tag, panel in group.items():
            source = PANELS[tag][0]
            panels[tag] = panel.sha256
            files = []
            for slope in SLOPES:
                label = "dir" if slope == GROWING.alpha else f"tail{round(slope * 100)}"
                path = root / f"cg169-{tag}-{size}-262x16{label}mean-u{target}-a.jsonl"
                checkpoint = _mean_id(path, paths)
                if checkpoints.setdefault(size, checkpoint) != checkpoint:
                    raise ValueError(f"Changed temporal mean across slopes or domains in {path}")
                data = _scores(path, size, panel, source, slope)
                if tag not in references:
                    _check_corpus(panel.corpus, data.rows, HISTORY_GRID, [source], 0)
                    references[tag] = data
                else:
                    _check_match(references[tag].rows, data.rows)
                    if data.lengths != references[tag].lengths:
                        raise ValueError(f"Changed prompt or target token counts in {path}")
                if files:
                    parity[path.name] = _protected(files[0], data, path)
                files.append(data)
            rows = [s for _, s in sorted(files[0].rows.items()) if s.condition == "128k"]
            if tag == "project262" and exclude_overlap is not None:
                skip = overlapping_uid(panel.sha256, (r.uid for r in rows), exclude_overlap)
                rows = [r for r in rows if r.uid != skip]
                if not rows:
                    raise ValueError("Exclusion would leave no projects")
            documents[tag] = len(rows)
            seed = SEED + int(tag in GROUPS["fresh"])
            draws = _draws(rows, [data.rows for data in files], RESAMPLES, seed)["micro"]
            values = draws.reshape(len(draws), len(files), 2)
            delta = values - values[:, :1]
            # G64 is 64K minus full. Every 64K loss matched exactly above.
            sources[source] = np.dstack((delta, -delta[:, :, 1]))
        return np.stack((sources["book"], sources["code"]))

    predictions, coefficients, frequencies = {}, {}, {}
    selected = None
    if donors:
        samples = [read(size, cross) for size in donors]
        average = np.mean(samples, axis=0)
        predictions = {"quadratic": average, "nearest": samples[-1], "zero": np.zeros_like(average)}
        coefficients, choices = _selection(average)
        selected = float(choices[0])
        frequencies = {slope: float(np.mean(choices[1:] == slope)) for slope in SLOPES}

    observed, errors, maxima = None, {}, {}
    if verify:
        actual = read(recipient, fresh or cross)
        observed = _summary(actual)
        for method, estimate in predictions.items():
            diff = estimate - actual
            errors[method] = _summary(diff)
            maxima[method] = {
                source: _estimate(np.abs(x[..., METRICS.index("full")]).max(axis=1))
                for source, x in _domains(diff).items()
            }
    forecast = {method: _summary(value) for method, value in predictions.items()}
    return Result(
        recipient,
        BUDGETS[recipient],
        donors,
        panels,
        exclude_overlap,
        documents,
        checkpoints,
        parity,
        forecast,
        coefficients,
        selected,
        frequencies,
        observed,
        errors,
        maxima,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, default="cross")
    parser.add_argument("--recipient", choices=BUDGETS, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.recipient,
        verify=args.verify,
        fresh=panel_paths(args.corpus_dir, "fresh") if args.panel == "fresh" else None,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
