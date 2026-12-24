# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast shrinking a four-save direct 262K mean toward the 65K handoff.

    uv run python -m logbooks.169-mochiko-context.handoff_effect \
        --panel cross --exclude-overlap --recipient d1536 --target 754

Changes subtract the uniform mean. Quarter predicts one quarter of the
parent-minus-mean change. For haglobal, preserve keeps the same three
short-loss changes and holds G64 at the mean, implying the full loss.
For haglobal_minus_haall, preserve contrasts this projection with quarter.
Zero predicts no effect. Errors subtract observations. By default --verify
opens haall and haglobal. With --boost, those measurements are inputs to a
forecast of haboost alone, and only --verify opens haboost. Linear extends
the observed effect from .75 and 1 to 1.5 global displacement. Hold copies
haglobal. Native bits can come from conditional score aliases.

Joint requires at least .0005 lower full BPB, higher G64 and at most .0005
higher 4K, 16K and 64K BPB than the parent. Against the uniform mean, full
loss may rise and G64 may fall by at most .0005. Pool bytes within each
domain. Book_code weights domains equally. Both_sources requires book and
code to pass together. Intervals resample paired documents conditional on
these checkpoints.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_corpus, _check_match, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _passes, _scores
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .handoff_mean import PARENT_WEIGHT, WINDOWS, Scope, checkpoint_id
from .horizon_262 import METRICS, _summary
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_horizon import _domains, _joint
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .pool_effect import Metrics
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .train import DIRECT_65K

ARMS = {"haall": Scope.ALL, "haglobal": Scope.PRESERVE_GLOBAL}
BOOST = "haboost"
CONTRAST = "haglobal_minus_haall"


@dataclass(frozen=True)
class Effect:
    prediction: dict[str, Metrics]
    actual: Metrics | None
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    minus_parent: dict[str, Metrics] | None


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    levels: dict[str, dict[str, Metrics]]
    outcomes: dict[str, dict[str, Effect]]
    joint: dict[str, dict[str, dict[str, Joint]]]


def _treatment(path: Path, scope: Scope, parent: str, mean: str) -> tuple[str, Endpoint]:
    with path.open() as rows:
        first = json.loads(next(rows))
        identity = checkpoint_id(first)
        source = Endpoint(**first["parent_source"])
        if source.path != parent or first["scope"] != scope:
            raise ValueError(f"Unexpected handoff checkpoint or scope in {path}")
        uniform = TemporalMean(tuple(Endpoint(**item) for item in first["temporal_sources"]))
        if uniform.metadata()["checkpoint"] != mean:
            raise ValueError(f"Treatment does not use the scored uniform mean in {path}")
        if any(checkpoint_id(row) != identity for row in map(json.loads, rows)):
            raise ValueError(f"Mixed handoff identities in {path}")
    return identity, source


def _read(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    target: int,
    arms: dict[str, Scope],
    exclude_overlap: str | None,
) -> tuple[dict[str, str], dict[str, int], dict[str, np.ndarray]]:
    parent, start = DIRECT_65K[size]
    paths = []
    for step in WINDOWS[size, target]:
        run = DIRECT_END if size == "d2048" and step > 128 else PILOTS[size]
        paths.append(_checkpoint(f"grug/{run}", start + step))
    checkpoints, documents, draws = {}, {}, {}
    parents = set()
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        prefix = f"cg169-{tag}-{size}-"
        files = {
            "parent": root / f"{prefix}65dir-a.jsonl",
            "mean": root / f"{prefix}262x16dirmean-u{target}-a.jsonl",
        }
        ids = {"parent": _checkpoint(parent, start), "mean": _mean_id(files["mean"], paths)}
        for arm, scope in arms.items():
            path = files[arm] = root / f"{prefix}262x16{arm}-u{target}-a.jsonl"
            ids[arm], endpoint = _treatment(path, scope, ids["parent"], ids["mean"])
            parents.add(endpoint)
        if len(parents) > 1:
            raise ValueError("Different handoff manifests across treatments or panels")
        if checkpoints and checkpoints != ids:
            raise ValueError("Different checkpoint manifests across panels")
        checkpoints = ids
        data = {k: _scores(path, panel, source, size, ids[k]) for k, path in files.items()}
        reference = data["parent"]
        _check_corpus(panel.corpus, reference, HISTORY_GRID, [source], 0)
        for arm, scores in data.items():
            _check_match(reference, scores)
            if any(row.n_tokens != reference[k].n_tokens for k, row in scores.items()):
                raise ValueError(f"Changed target token counts in {files[arm]}")
        if tag == "project262" and exclude_overlap is not None:
            skip = overlapping_uid(panel.sha256, (r.uid for r in reference.values()), exclude_overlap)
            data = {k: {i: r for i, r in rows.items() if r.uid != skip} for k, rows in data.items()}
            if not data["parent"]:
                raise ValueError("Exclusion would leave an empty project panel")
        documents[source] = sum(r.condition == "full" for r in data["parent"].values())
        # Each reduction uses identical sorted IDs and draw seeds, independent of --verify.
        draws[source] = {}
        for arm, scores in data.items():
            views = _samples(data["parent"], [source], list(METRICS[:3]), [scores])[source]
            views["G64"] = views["64k"] - views["full"]
            draws[source][arm] = np.column_stack([views[m] for m in METRICS])
    return checkpoints, documents, {k: np.stack([draws["book"][k], draws["code"][k]]) for k in checkpoints}


def _effect(values: dict[str, np.ndarray], mean_change: np.ndarray | None) -> Effect:
    actual = values.get("actual")
    predictions = {k: v for k, v in values.items() if k != "actual"}
    errors = {} if actual is None else {k: v - actual for k, v in predictions.items()}
    return Effect(
        prediction={k: _summary(v) for k, v in predictions.items()},
        actual=_summary(actual) if actual is not None else None,
        error={k: _summary(v) for k, v in errors.items()},
        max_absolute_error={k: _estimate(abs(x).max(axis=1)) for k, x in errors.items()},
        minus_parent=None if mean_change is None else {k: _summary(v + mean_change) for k, v in values.items()},
    )


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    target: int,
    *,
    verify: bool = False,
    boost: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Predict the original two arms or extrapolate their observed effects to boosted global projections."""
    if (recipient, target) not in WINDOWS or not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Use a registered handoff window and one complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires project262")
    inputs = ARMS if verify or boost else {}
    if boost and verify:
        inputs = {**ARMS, BOOST: Scope.BOOST_GLOBAL}
    ids, documents, draws = _read(root, panels, recipient, target, inputs, exclude_overlap)
    change = draws["mean"] - draws["parent"]
    zero = np.zeros_like(change)
    if boost:
        hold = draws["haglobal"] - draws["mean"]
        linear = 3 * hold - 2 * (draws["haall"] - draws["mean"])
        values = {BOOST: {"linear": linear, "hold": hold, "zero": zero}}
    else:
        quarter = -PARENT_WEIGHT * change
        preserved = quarter.copy()
        preserved[..., 4] = 0
        preserved[..., 3] = preserved[..., 2]
        values = {
            "haall": {"quarter": quarter, "zero": zero},
            "haglobal": {"quarter": quarter, "preserve": preserved, "zero": zero},
            CONTRAST: {"preserve": preserved - quarter, "zero": zero},
        }
    arms = (BOOST,) if boost else tuple(ARMS)
    if verify:
        for arm in arms:
            values[arm]["actual"] = draws[arm] - draws["mean"]
        if not boost:
            values[CONTRAST]["actual"] = draws["haglobal"] - draws["haall"]

    joint, levels, outcomes = {}, {}, {}
    for arm in arms:
        joint[arm] = {}
        for name, delta in values[arm].items():
            parent_ok = np.stack([_passes(v) for v in _domains(change + delta).values()])
            mean_ok = np.stack([(v[:, 3] <= TOLERANCE) & (v[:, 4] >= -TOLERANCE) for v in _domains(delta).values()])
            joint[arm][name] = _joint(parent_ok & mean_ok)
    for source, mean_change in _domains(change).items():
        levels[source] = {k: _summary(_domains(v)[source]) for k, v in draws.items()}
        outcomes[source] = {
            arm: _effect({k: _domains(v)[source] for k, v in methods.items()}, None if arm == CONTRAST else mean_change)
            for arm, methods in values.items()
        }
    return Result(
        recipient,
        target,
        WINDOWS[recipient, target],
        ids,
        {tag: p.sha256 for tag, p in panels.items()},
        documents,
        exclude_overlap,
        levels,
        outcomes,
        joint,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=PILOTS, required=True)
    parser.add_argument("--target", type=int, choices=sorted({t for _, t in WINDOWS}), required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--boost", action="store_true", help="Use measured haall and haglobal to forecast haboost")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        args.target,
        verify=args.verify,
        boost=args.boost,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
