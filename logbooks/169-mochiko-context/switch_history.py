# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Predict the benefit of access to training history after a delayed switch.

    uv run python -m logbooks.169-mochiko-context.switch_history --recipient d1536

Before verification, the only recipient score comes from its raw 65K handoff.
Fit the full-minus-cut change in G64 against swapped minus 64K BPB at
handoff, separately within books and code. Average domains equally.
Refit through the origin within paired exchange block resamples. On
--fresh freeze calibration and resample the new panel. With --verify also
decompose the natural switch effect using paired document intervals.

--max-bridge-bytes 4096 restricts calibration and evaluation to complete
two-document exchanges with at most 4096 extra shared UTF-8 bytes beyond
64K in each direction. Sizes count retained documents per exchange panel.
The separate full_panel_contrasts use ordinary documents without the bridge
filter. The project overlap option still removes the hit from those contrasts.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import panel_paths
from .direct_transfer import Panel
from .exchange_gap import Block, _draws, _read
from .matched_exposure import INHERITED
from .mean_horizon import Comparison, _compare, _domains
from .pool_audit import overlapping_uid
from .prefix_swap import Model, _bridges, paired_blocks, verified_scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .split_plan import FRACTIONAL_CUT, FRACTIONAL_MATCHED, FRACTIONAL_SPLIT, FRACTIONAL_TARGETS, fractional_steps
from .switch_transfer import WIDTHS, _panel_levels
from .temporal_mean import _source_paths


@dataclass(frozen=True)
class Mechanism:
    gain: Estimate
    true_benefit: Estimate
    less_distraction: Estimate
    distraction_at_least_half: bool
    fraction_at_least_half: float


@dataclass(frozen=True)
class Projection:
    handoff_cost: Estimate
    prediction: dict[str, Estimate]
    effect: Mechanism | None
    errors: dict[str, Estimate]
    absolute_error: dict[str, Estimate]


@dataclass(frozen=True)
class Result:
    recipient: str
    digests: dict[str, str]
    checkpoints: dict[str, str]
    excluded: str | None
    sizes: dict[str, int]
    donors: dict[str, dict[str, Mechanism]]
    slopes: dict[str, Estimate]
    results: dict[str, Projection]
    contrasts: dict[str, Comparison]


def _trial(size: str, key: str) -> tuple[str, list[str]]:
    steps = fractional_steps(size, split=True)
    n = FRACTIONAL_TARGETS[size]
    if key == "handoff":
        return f"65matched-u{n // 2}", [_checkpoint(f"grug/{FRACTIONAL_MATCHED[size]}", steps[2])]
    pilot = {"full": FRACTIONAL_SPLIT, "cut": FRACTIONAL_CUT}[key][size]
    token = "aligned" if key == "full" else "cut"
    final = _checkpoint(f"grug/{pilot}", steps[-1])
    return f"262x16split{token}mean-u{n}", list(_source_paths(final, list(steps)))


def _panel(
    root: Path,
    corpus_dir: Path,
    tag: str,
    panel: Panel,
    trials: list[tuple[str, str]],
    models: dict[str, Model],
    digests: dict[str, str],
    sizes: dict[str, int],
    exclude: str | None,
    *,
    max_bridge_bytes: int | None = None,
) -> np.ndarray:
    digest, examples = _read(corpus_dir / f"m169-{tag}-m64-marin.jsonl.gz")
    plan = corpus_dir / f"m169-{tag}-pairs64.json"
    source = PANELS[tag][0]
    if examples[0].source != source:
        raise ValueError(f"Wrong domain for {tag}")
    digests[tag] = panel.sha256
    digests[tag + "_exchange"] = digest
    digests[tag + "_plan"] = json.loads(plan.read_text())["sha256"]
    scores = []
    manifests = {}
    for size, key in trials:
        label, expected = _trial(size, key)
        variant = f"{size}-{label}-a.jsonl"
        original = root / f"cg169-{tag}-{variant}"
        swap = root / f"cg169-m64{tag}-{variant}"
        data = verified_scores(examples, digest, original, swap, "64k")
        model = data.model
        if data.original_hash != panel.sha256 or model.size != size or model.attention != INHERITED:
            raise ValueError(f"Unexpected original panel, size or attention in {original}")
        if any(k != "checkpoint_metadata_sha256" for k in json.loads(model.overrides)):
            raise ValueError(f"Unexpected intervention in {original}")
        actual = [e.path for e in model.endpoints] or [model.checkpoint]
        if actual != expected or models.setdefault(variant, model) != model:
            raise ValueError(f"Wrong or inconsistent model in {original}")
        for endpoint in model.endpoints:
            if manifests.setdefault(endpoint.path, endpoint) != endpoint:
                raise ValueError(f"Inconsistent source manifest in {original}")
        if scores and scores[0].counts != data.counts:
            raise ValueError(f"Different native token counts in {original}")
        scores.append(data)
    groups = paired_blocks(examples, "64k", plan, scores)
    if exclude and tag == "project262":
        skip = overlapping_uid(panel.sha256, (ex.uid for ex in examples), exclude)
        groups = [g for g in groups if all(ex.uid != skip for ex in g)]
    units = []
    for group in groups:
        bridge = _bridges(group, "64k")
        if max_bridge_bytes is not None and (len(group) != 2 or bridge > max_bridge_bytes):
            continue
        bits = np.array(
            [[sum(s.bits[source, ex.uid, cap] for ex in group) for cap in ("64k", "full", "swapped")] for s in scores]
        )
        units.append(Block(len(group), sum(len(ex.target.encode()) for ex in group), (bridge, bridge), bits))
    if not units:
        raise ValueError(f"No complete exchange blocks remain in {tag}")
    sizes[tag] = sum(unit.documents for unit in units)
    return _draws(source, units).swapaxes(0, 1)


def _gain(x: np.ndarray) -> np.ndarray:
    return x[..., 0] - x[..., 1]


def _cost(x: np.ndarray) -> np.ndarray:
    return x[..., 2] - x[..., 0]


def _mechanism(delta: np.ndarray) -> Mechanism:
    gain = _gain(delta)
    relief = -_cost(delta)
    half = (gain > 0) & (relief >= gain / 2)
    return Mechanism(_estimate(gain), _estimate(gain - relief), _estimate(relief), bool(half[0]), float(half[1:].mean()))


def _project(
    donors: list[np.ndarray],
    recipient: np.ndarray,
    *,
    fresh: bool,
) -> tuple[dict[str, Estimate], dict[str, Projection]]:
    x = np.stack([_cost(a[0]) for a in donors])
    y = np.stack([_gain(a[1] - a[2]) for a in donors])
    denominator = (x * x).sum(axis=0)
    if np.any(denominator == 0):
        raise ValueError("No variation from zero in the calibration costs")
    slope = (x * y).sum(axis=0) / denominator
    mean = y.mean(axis=0)
    cost = _cost(recipient[0])
    forecast = {
        "cost": (slope[:, :1] if fresh else slope) * cost,
        "mean": np.broadcast_to(mean[:, :1], cost.shape) if fresh else mean,
        "zero": np.zeros_like(cost),
    }
    actual = _domains(recipient[1] - recipient[2]) if len(recipient) == 3 else {}
    values = {}
    for name, c in _domains(cost).items():
        predictions = {k: _domains(v)[name] for k, v in forecast.items()}
        errors = {k: v - _gain(actual[name]) for k, v in predictions.items()} if actual else {}
        values[name] = Projection(
            _estimate(c),
            {k: _estimate(v) for k, v in predictions.items()},
            _mechanism(actual[name]) if actual else None,
            {k: _estimate(v) for k, v in errors.items()},
            {k: _estimate(abs(v)) for k, v in errors.items()},
        )
    return {k: _estimate(v) for k, v in zip(("book", "code"), slope, strict=True)}, values


def _contrast(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    exclude: str | None,
) -> dict[str, Comparison]:
    means = {}
    arms = [(size, "scaled"), (size, "cut")]
    base, full, check, cut = np.stack(
        [_panel_levels(root, tag, panel, arms, means, exclude) for tag, panel in panels.items()], axis=1
    )
    if not np.array_equal(base, check):
        raise ValueError("Mismatched 65K continuation")
    return {
        "full_minus_cut": _compare(full - cut),
        "cut_minus_continuation": _compare(cut - base),
        "full_minus_continuation": _compare(full - base),
    }


def fit(
    root: Path,
    corpus_dir: Path,
    recipient: str,
    *,
    verify: bool = False,
    fresh: bool = False,
    exclude: str | None = None,
    max_bridge_bytes: int | None = None,
) -> Result:
    """Filter exchange blocks for the mechanism only. Contrasts use ordinary document panels."""
    if recipient not in WIDTHS[1:]:
        raise ValueError("Need a smaller donor width")
    if max_bridge_bytes is not None and max_bridge_bytes < 0:
        raise ValueError("Expected a nonnegative bridge limit")
    donors = WIDTHS[: WIDTHS.index(recipient)]
    digests, sizes, models = {}, {}, {}

    def read(group: str, trials: list[tuple[str, str]]) -> np.ndarray:
        panels = panel_paths(corpus_dir, group)
        return np.stack(
            [
                _panel(
                    root,
                    corpus_dir,
                    tag,
                    panels[tag],
                    trials,
                    models,
                    digests,
                    sizes,
                    exclude,
                    max_bridge_bytes=max_bridge_bytes,
                )
                for tag in GROUPS[group]
            ],
            axis=1,
        )

    keys = ("handoff", "full", "cut")
    smaller = read("cross", [(d, k) for d in donors for k in keys])
    calibration = list(np.split(smaller, len(donors)))
    panel = "fresh" if fresh else "cross"
    held = read(panel, [(recipient, k) for k in (keys if verify else keys[:1])])
    slopes, predictions = _project(calibration, held, fresh=fresh)
    panels = panel_paths(corpus_dir, panel)
    return Result(
        recipient,
        digests,
        {k: m.checkpoint for k, m in models.items()},
        exclude,
        sizes,
        {
            d: {k: _mechanism(v) for k, v in _domains(a[1] - a[2]).items()}
            for d, a in zip(donors, calibration, strict=True)
        },
        slopes,
        predictions,
        _contrast(root, panels, recipient, exclude) if verify else {},
    )


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=WIDTHS[1:], required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--max-bridge-bytes",
        type=int,
        metavar="N",
        help="Keep pairs only, with at most N shared UTF-8 bytes beyond 64K in both swaps (e.g. 4096)",
    )
    parser.add_argument(
        "--exclude-overlap",
        type=str.lower,
        metavar="HEX",
        help="Drop the entire exchange block for the hit and only the hit in ordinary document comparisons",
    )
    args = parser.parse_args(argv)
    result = fit(
        args.root,
        args.corpus_dir,
        args.recipient,
        verify=args.verify,
        fresh=args.fresh,
        exclude=args.exclude_overlap,
        max_bridge_bytes=args.max_bridge_bytes,
    )
    report = asdict(result)
    if args.max_bridge_bytes is not None:
        report.update(max_bridge_bytes=args.max_bridge_bytes, pairs_only=True)
        report["full_panel_contrasts"] = report.pop("contrasts")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
