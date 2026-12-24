# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the terminal 262K weight mean from a common training milestone.

    uv run python -m logbooks.169-mochiko-context.mean_width \
        --recipient d2048 --panel cross --exclude-overlap

Primary adds the average smaller-width change from each donor's anchor
to its final four-save mean. Compare the nearest donor, an OLS trend in log
width with two or more donors, and holding the anchor. Relative transfers
short-loss changes divided by donor anchor 64K BPB and changes in G64/64K
BPB, then reconstructs full BPB from the predicted 64K level and gain ratio.

The default anchor is the direct 65K parent. With --anchor progress use the
ordinary four-save means around 7% of the budget. The smaller widths use
separate matched pilots through updates 7, 18 and 53 and the original direct
terminal runs. D2048 uses its direct mean at 128. With --anchor staged only
the D2048 recipient switches to staged means at 128 and 1833.

Only --verify opens the recipient terminal score. Pool bytes within source,
then weight the two source forecasts equally. Joint success requires lower
full BPB, higher G64 and at most .0005 added 4K, 16K and 64K loss relative
to the recipient anchor. Both_sources requires both domains on the same
draw. Intervals resample paired documents conditional on these runs.
Errors subtract observations. Negative minus_hold favors the method on
the largest absolute error among the five metrics.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .analysis import _check_corpus, _check_match
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .doubling_262 import Error, Metrics, _verify
from .fourth_width import DONORS, RECIPIENT, WEIGHTS
from .horizon_262 import GRID, METRICS, _summary
from .joint_quality import GUARDS, Joint, _joint
from .long_books import HISTORY_GRID
from .mean_horizon import _domains
from .mean_ladder import _paths
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .progress_recipes import PILOTS, WINDOWS
from .recipe_262 import _save as _d2048_save
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .risk_interleave import _draws
from .temporal_mean import SAVES
from .train import DIRECT_65K

WIDTHS = (*DONORS, RECIPIENT)
type Levels = dict[str, np.ndarray]


class Anchor(StrEnum):
    PARENT = "parent"
    PROGRESS = "progress"
    STAGED = "staged"


@dataclass(frozen=True)
class Outcome:
    levels: dict[str, Metrics]
    change: dict[str, Metrics]
    joint: dict[str, Joint]


@dataclass(frozen=True)
class Result:
    recipient: str
    windows: dict[str, tuple[int, ...]]
    log_width_weights: dict[str, float]
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    donor_changes: dict[str, dict[str, Metrics]]
    forecast: dict[str, Outcome]
    actual: Outcome | None
    errors: dict[str, dict[str, Error]]


def _runs(size: str, anchor: Anchor, terminal: bool) -> dict[str, tuple[str, list[str]]]:
    parent, start = DIRECT_65K[size]
    staged = anchor == Anchor.STAGED and size == RECIPIENT
    branch = "ih" if staged else "dir"
    if anchor == Anchor.PARENT:
        runs = {"parent": ("65dir", [_checkpoint(parent, start)])}
    else:
        steps = WINDOWS[size]
        if size == RECIPIENT:
            paths = [_d2048_save("staged" if staged else "direct", t) for t in steps]
            label = branch
        else:
            paths = [_checkpoint(f"grug/{PILOTS[size, 'ordinary']}", start + t) for t in steps]
            label = "progressordinary"
        key = "staged" if staged else "progress"
        runs = {key: (f"262x16{label}mean-u{steps[-1]}", paths)}
    if terminal:
        paths = [_d2048_save("staged", t) for t in GRID[size][-SAVES:]] if staged else _paths(size, BUDGETS[size])
        runs["mean"] = f"262x16{branch}mean-u{BUDGETS[size]}", paths
    return runs


def _read(
    root: Path,
    panels: dict[str, Panel],
    parents: tuple[str, ...],
    endpoints: tuple[str, ...],
    exclude: str | None,
    anchor: Anchor,
) -> tuple[dict[str, dict[str, str]], dict[str, int], Levels, Levels]:
    checkpoints, reference, documents = {}, {}, {}
    base, final = {}, {}
    for size in parents:
        checkpoints[size] = {}
        for key, (stem, paths) in _runs(size, anchor, size in endpoints).items():
            samples = {}
            for tag, panel in panels.items():
                source = PANELS[tag][0]
                path = root / f"cg169-{tag}-{size}-{stem}-a.jsonl"
                identity = paths[0] if key == "parent" else _mean_id(path, paths)
                if checkpoints[size].setdefault(key, identity) != identity:
                    raise ValueError(f"Different mean checkpoints across domains at {size}")
                data = _scores(path, panel, source, size, identity)
                if tag not in reference:
                    _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                    reference[tag] = data
                else:
                    _check_match(reference[tag], data)
                    if any(row.n_tokens != reference[tag][k].n_tokens for k, row in data.items()):
                        raise ValueError(f"Changed target token counts in {path}")
                if tag == "project262" and exclude is not None:
                    skip = overlapping_uid(panel.sha256, (r.uid for r in data.values()), exclude)
                    data = {k: row for k, row in data.items() if row.uid != skip}
                    if not data:
                        raise ValueError("Exclusion would leave an empty project panel")
                documents[source] = sum(row.condition == "full" for row in data.values())
                samples[source] = _draws(source, data)
            levels = final if key == "mean" else base
            levels[size] = np.stack([samples["book"], samples["code"]])
    return checkpoints, documents, base, final


def _predict(recipient: str, donors: tuple[str, ...], base: Levels, final: Levels) -> tuple[Levels, dict[str, float]]:
    anchor = base[recipient]
    start = np.stack([base[d] for d in donors])
    end = np.stack([final[d] for d in donors])
    delta = end - start
    forecasts = {"primary": anchor + delta.mean(axis=0), "nearest": anchor + delta[-1], "hold": anchor}
    coefficients = {}
    if len(donors) >= 2:
        if recipient == RECIPIENT:
            weights = WEIGHTS
        else:
            a, b, c = np.log([int(d[1:]) for d in (*donors, recipient)])
            weights = np.array([(b - c) / (b - a), (c - a) / (b - a)])
        coefficients = dict(zip(donors, weights.tolist(), strict=True))
        forecasts["log_width"] = anchor + np.tensordot(weights, delta, axes=1)

    if any(np.any(x[..., 2] <= 0) for x in (anchor, start, end)):
        raise ValueError("Relative transfer needs positive 64K BPB")
    short = anchor[..., :3] + anchor[..., 2:3] * (delta[..., :3] / start[..., 2:3]).mean(axis=0)
    ratio_change = end[..., 4] / end[..., 2] - start[..., 4] / start[..., 2]
    gain = short[..., 2] * (anchor[..., 4] / anchor[..., 2] + ratio_change.mean(axis=0))
    forecasts["relative"] = np.concatenate((short, (short[..., 2] - gain)[..., None], gain[..., None]), axis=-1)
    return forecasts, coefficients


def _report(values: np.ndarray, parent: np.ndarray) -> Outcome:
    levels, changes = _domains(values), _domains(values - parent)
    passed, margins = {}, {}
    for source, delta in changes.items():
        slack = TOLERANCE - delta[:, [METRICS.index(k) for k in GUARDS]].max(axis=1)
        passed[source] = (slack >= 0) & (delta[:, 3] < 0) & (delta[:, 4] > 0)
        margins[source] = np.minimum.reduce([slack, -delta[:, 3], delta[:, 4]])
    passed["both_sources"] = passed["book"] & passed["code"]
    margins["both_sources"] = np.minimum(margins["book"], margins["code"])
    return Outcome(
        {s: _summary(x) for s, x in levels.items()},
        {s: _summary(x) for s, x in changes.items()},
        {s: _joint(x, margins[s]) for s, x in passed.items()},
    )


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str = RECIPIENT,
    *,
    anchor: Anchor = Anchor.PARENT,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Transfer terminal changes at strictly smaller widths onto the recipient anchor."""
    anchor = Anchor(anchor)
    if anchor == Anchor.STAGED and recipient != RECIPIENT:
        raise ValueError("The staged anchor requires d2048")
    if recipient not in WIDTHS[1:] or not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Choose a recipient with smaller donors and a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires cross")
    donors = WIDTHS[: WIDTHS.index(recipient)]
    widths = (*donors, recipient)
    checkpoints, documents, base, final = _read(
        root, panels, widths, widths if verify else donors, exclude_overlap, anchor
    )
    actual = final.pop(recipient) if verify else None
    forecasts, coefficients = _predict(recipient, donors, base, final)
    errors = {}
    if actual is not None:
        for source, truth in _domains(actual).items():
            predictions = {k: _domains(x)[source] for k, x in forecasts.items()}
            errors[source] = _verify(predictions, truth).methods
    return Result(
        recipient,
        {d: GRID[d][-SAVES:] for d in widths},
        coefficients,
        checkpoints,
        {tag: p.sha256 for tag, p in panels.items()},
        documents,
        exclude_overlap,
        {d: {s: _summary(y) for s, y in _domains(final[d] - base[d]).items()} for d in donors},
        {k: _report(x, base[recipient]) for k, x in forecasts.items()},
        _report(actual, base[recipient]) if actual is not None else None,
        errors,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=WIDTHS[1:], default=RECIPIENT)
    parser.add_argument("--anchor", choices=list(Anchor), type=Anchor, default=Anchor.PARENT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        anchor=args.anchor,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
