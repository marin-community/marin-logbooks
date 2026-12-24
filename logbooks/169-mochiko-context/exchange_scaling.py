# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast how benefit and distraction change after 64 direct 262K updates.

    uv run python -m logbooks.169-mochiko-context.exchange_scaling \
        --panel cross --recipient d2048

Compare the 65K handoff and uniform four-save means at 64 and the nominal
endpoint of each width. Benefit = swapped minus full BPB. Distractor cost =
swapped minus 64K BPB. Their difference is G64. A change in G64 is the sum
of the change in benefit and the reduction in distractor cost.

Primary holds benefit fixed and transfers the fraction of signed cost
recovered by smaller widths between 64 and their own endpoints. Divide
summed reductions by summed initial cost, clipping to [0,1], or use zero
for a nonpositive denominator. Fit separately per source and paired draw.
Hold leaves both components unchanged. Mean adds the mean signed BPB
changes at smaller widths. Predictions are endpoint levels. Errors subtract
measurements. Only --verify reads the recipient endpoint. D768 is descriptive.

Pool target bytes within source, then average sources equally. Intervals
resample whole exchange blocks conditional on training and assignments.
Pairs_4096 keeps complete pairs with at most 4096 extra shared UTF-8 bytes
beyond 64K in both directions. An excluded project removes its whole block.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate
from .chunk_effect import panel_paths
from .density_effect import PROJECT_OVERLAP
from .direct_262 import BUDGETS, DIRECT_END, PILOTS
from .direct_transfer import Panel
from .exchange_gap import BRIDGE_LIMIT, Block, _draws, _metrics, _read
from .handoff_mean import WINDOWS
from .matched_exposure import INHERITED
from .pool_audit import overlapping_uid
from .prefix_swap import Model, _bridges, paired_blocks, verified_scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .switch_history import Mechanism, _cost, _gain, _mechanism
from .train import DIRECT_65K

START = 64
COMPONENTS = ("benefit", "distractor_cost", "gain")
type Trial = tuple[str, int]
type Metrics = dict[str, Estimate]


@dataclass(frozen=True)
class Observations:
    parent: Metrics
    at_64: Metrics
    at_64_minus_parent: Mechanism
    endpoint: Metrics | None
    endpoint_minus_parent: Mechanism | None
    endpoint_minus_64: Mechanism | None


@dataclass(frozen=True)
class Projection:
    prediction: dict[str, Metrics]
    error: dict[str, Metrics]
    absolute_gain_error: dict[str, Estimate]
    max_absolute_error: dict[str, Estimate]


@dataclass(frozen=True)
class Domain:
    documents: int
    pairs: int
    trios: int
    target_bytes: int
    observations: dict[str, Observations]
    forecast: Projection | None


@dataclass(frozen=True)
class Summary:
    recovery_fraction: dict[str, Estimate]
    domains: dict[str, Domain]


@dataclass(frozen=True)
class Result:
    recipient: str
    donors: tuple[str, ...]
    endpoints: dict[str, int]
    checkpoints: dict[str, str]
    digests: dict[str, str]
    exclude_overlap: str | None
    primary: Summary
    pairs_4096: Summary


def _paths(size: str, step: int) -> list[str]:
    parent, start = DIRECT_65K[size]
    if not step:
        return [_checkpoint(parent, start)]
    # A rolling D2048 window can straddle the restart at update 128.
    return [
        _checkpoint("grug/" + (DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]), start + t)
        for t in WINDOWS[size, step]
    ]


def _blocks(
    root: Path,
    tag: str,
    panel: Panel,
    keys: list[Trial],
    models: dict[str, Model],
    digests: dict[str, str],
    exclude: str | None,
) -> list[Block]:
    base = panel.corpus.parent / f"m169-{tag}"
    digest, examples = _read(Path(f"{base}-m64-marin.jsonl.gz"))
    plan = Path(f"{base}-pairs64.json")
    source = PANELS[tag][0]
    if examples[0].source != source:
        raise ValueError(f"Wrong document source in {tag}")
    scores, manifests = [], {}
    for size, step in keys:
        label = f"262x16dirmean-u{step}" if step else "65dir"
        variant = f"{size}-{label}"
        orig = root / f"cg169-{tag}-{variant}-a.jsonl"
        swap = root / f"cg169-m64{tag}-{variant}-a.jsonl"
        data = verified_scores(examples, digest, orig, swap, "64k")
        model = data.model
        if data.original_hash != panel.sha256 or model.size != size or model.attention != INHERITED:
            raise ValueError(f"Unexpected panel, width or attention in {orig}")
        if set(json.loads(model.overrides)) - {"checkpoint_metadata_sha256"}:
            raise ValueError(f"Unexpected intervention in {orig}")
        paths = [e.path for e in model.endpoints] if step else [model.checkpoint]
        if paths != _paths(size, step) or models.setdefault(variant, model) != model:
            raise ValueError(f"Wrong trajectory or inconsistent model in {orig}")
        for endpoint in model.endpoints:
            if manifests.setdefault(endpoint.path, endpoint) != endpoint:
                raise ValueError(f"Changed manifest in overlapping windows in {orig}")
        if scores and scores[0].counts != data.counts:
            raise ValueError(f"Changed prompt or target token counts in {orig}")
        scores.append(data)

    groups = paired_blocks(examples, "64k", plan, scores)
    digests[tag] = panel.sha256
    digests[f"{tag}_exchange"] = digest
    digests[f"{tag}_plan"] = json.loads(plan.read_text())["sha256"]
    skip = None
    if tag == "project262" and exclude is not None:
        skip = overlapping_uid(panel.sha256, (ex.uid for ex in examples), exclude)
    units = []
    for group in groups:
        bridge = _bridges(group, "64k")
        if any(ex.uid == skip for ex in group):
            continue
        bits = np.array(
            [[sum(s.bits[source, ex.uid, c] for ex in group) for c in ("64k", "full", "swapped")] for s in scores]
        )
        units.append(Block(len(group), sum(len(ex.target.encode()) for ex in group), (bridge, bridge), bits))
    if not units:
        raise ValueError(f"No complete exchange blocks remain in {tag}")
    return units


def _observations(values: dict[Trial, np.ndarray], size: str) -> Observations:
    parent = values[size, 0]
    start = values[size, START]
    end = values.get((size, BUDGETS[size]))
    return Observations(
        _metrics(parent),
        _metrics(start),
        _mechanism(start - parent),
        _metrics(end) if end is not None else None,
        _mechanism(end - parent) if end is not None else None,
        _mechanism(end - start) if end is not None else None,
    )


def _components(levels: np.ndarray) -> np.ndarray:
    return np.column_stack((levels[:, 2] - levels[:, 1], _cost(levels), _gain(levels)))


def _predict(
    values: dict[Trial, np.ndarray], donors: tuple[str, ...], recipient: str
) -> tuple[dict[str, np.ndarray], Estimate]:
    changes = np.stack([values[s, BUDGETS[s]] - values[s, START] for s in donors])
    cost = np.sum([_cost(values[s, START]) for s in donors], axis=0)
    reduction = -_cost(changes).sum(axis=0)
    fraction = np.divide(reduction, cost, out=np.zeros_like(cost), where=cost > 0).clip(0, 1)
    start = values[recipient, START]
    hold = _components(start)
    recovered = fraction * _cost(start)
    primary = hold + recovered[:, None] * np.array([0, -1, 1])
    return {"primary": primary, "hold": hold, "mean": hold + _components(changes.mean(axis=0))}, _estimate(fraction)


def _projection(predictions: dict[str, np.ndarray], end: np.ndarray | None) -> Projection:
    def summary(x: np.ndarray) -> Metrics:
        return {m: _estimate(y) for m, y in zip(COMPONENTS, x.T, strict=True)}

    errors = {} if end is None else {k: p - _components(end) for k, p in predictions.items()}
    return Projection(
        {k: summary(x) for k, x in predictions.items()},
        {k: summary(x) for k, x in errors.items()},
        {k: _estimate(abs(x[:, 2])) for k, x in errors.items()},
        {k: _estimate(abs(x).max(axis=1)) for k, x in errors.items()},
    )


def _summarize(
    data: dict[str, list[Block]], keys: list[Trial], donors: tuple[str, ...], recipient: str, limit: int | None
) -> Summary:
    selected = {
        s: [b for b in units if limit is None or (b.documents == 2 and max(b.max_bridge_bytes) <= limit)]
        for s, units in data.items()
    }
    draws, predictions, fractions = {}, {}, {}
    for source, units in selected.items():
        if not units:
            continue
        # Draws depend only on the source and block count. Reducing each model
        # separately keeps every forecast bitwise invariant under --verify.
        draws[source] = {
            key: _draws(source, [replace(b, bits=b.bits[i]) for b in units])[:, 0] for i, key in enumerate(keys)
        }
        if donors:
            predictions[source], fractions[source] = _predict(draws[source], donors, recipient)
    if len(draws) == 2:
        draws["book_code"] = {k: (draws["book"][k] + draws["code"][k]) / 2 for k in keys}
        if donors:
            predictions["book_code"] = {k: (x + predictions["code"][k]) / 2 for k, x in predictions["book"].items()}
        selected["book_code"] = selected["book"] + selected["code"]
    else:
        selected["book_code"] = []
    domains = {}
    for source, units in selected.items():
        observed, projection = {}, None
        if units:
            observed = {size: _observations(draws[source], size) for size in (*donors, recipient)}
            if donors:
                projection = _projection(predictions[source], draws[source].get((recipient, BUDGETS[recipient])))
        pairs = sum(b.documents == 2 for b in units)
        domains[source] = Domain(
            sum(b.documents for b in units),
            pairs,
            len(units) - pairs,
            sum(b.target_bytes for b in units),
            observed,
            projection,
        )
    return Summary(fractions, domains)


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Measure paired changes and transfer the distraction reduction from smaller widths."""
    if panels.keys() != set(GROUPS["cross"]) or recipient not in BUDGETS:
        raise ValueError("Use both cross panels and a registered recipient")
    donors = tuple(size for size, n in BUDGETS.items() if n < BUDGETS[recipient])
    ends = {size: BUDGETS[size] for size in (*donors, recipient)}
    keys = [(s, t) for s, n in ends.items() for t in (0, START, n) if s != recipient or t != n or verify]
    models, digests = {}, {}
    data = {
        PANELS[tag][0]: _blocks(root, tag, panel, keys, models, digests, exclude_overlap)
        for tag, panel in panels.items()
    }
    return Result(
        recipient,
        donors,
        ends,
        {k: m.checkpoint for k, m in models.items()},
        digests,
        exclude_overlap,
        _summarize(data, keys, donors, recipient, None),
        _summarize(data, keys, donors, recipient, BRIDGE_LIMIT),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=("cross",), required=True)
    parser.add_argument("--recipient", choices=BUDGETS, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
