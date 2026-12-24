# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast late D2048 G64 on paired original and exchanged prefixes.

    uv run python -m logbooks.169-mochiko-context.late_exchange \
        --panel cross --exclude-overlap --origin 512 --target 1833

Benefit is swapped minus full BPB. Distractor cost is swapped minus 64K
BPB. G64 is benefit minus cost. For each component the primary slope is
the average BPB change per doubling from 64 to 254 on D1024 and 64 to 754
on D1536. Own uses D2048 from 64 to the stated origin. Hold keeps both
components fixed. All positive updates refer to four-save weight means.
Only --verify reads the selected target. Errors subtract observations.

Average sources equally after pooling bytes within each. Intervals resample
whole exchange blocks jointly across widths and checkpoints. Pairs_4096
keeps complete pairs with at most 4096 extra shared UTF-8 bytes beyond 64K
in both directions. Project exclusion removes the entire affected block.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import _estimate
from .chunk_effect import panel_paths
from .density_effect import PANELS_USED, PROJECT_OVERLAP
from .direct_262 import BUDGETS
from .direct_transfer import Panel
from .exchange_gap import BRIDGE_LIMIT, Block, _draws, _metrics
from .exchange_scaling import COMPONENTS, START, Metrics, Projection, Trial, _blocks, _components, _projection
from .repeat_262 import GROUPS, PANELS
from .switch_history import Mechanism, _mechanism

SIZE = "d2048"
DONORS = {size: BUDGETS[size] for size in ("d1024", "d1536")}
ORIGINS = (512, 1024)
TARGETS = (1024, 1833)


@dataclass(frozen=True)
class Domain:
    documents: int
    pairs: int
    trios: int
    target_bytes: int
    levels: dict[str, Metrics]
    changes: dict[str, Mechanism]
    per_doubling: dict[str, Metrics]
    forecast: Projection | None
    absolute_error_minus_hold: dict[str, Metrics]


@dataclass(frozen=True)
class Result:
    origin: int
    target: int
    donors: dict[str, int]
    checkpoints: dict[str, str]
    digests: dict[str, str]
    exclude_overlap: str | None
    primary: dict[str, Domain]
    pairs_4096: dict[str, Domain]


def _domain(units: list[Block], x: dict[Trial, np.ndarray], origin: int, target: int) -> Domain:
    if not units:
        return Domain(0, 0, 0, 0, {}, {}, {}, None, {})
    rates = {size: (x[size, step] - x[size, START]) / math.log2(step / START) for size, step in DONORS.items()}
    rates["primary"] = np.mean(list(rates.values()), axis=0)
    parent, start, anchor = (x[SIZE, t] for t in (0, START, origin))
    rates["own"] = (anchor - start) / math.log2(origin / START)
    span = math.log2(target / origin)
    hold = _components(anchor)
    forecasts = {k: hold + _components(rates[k]) * span for k in ("primary", "own")}
    forecasts["hold"] = hold
    levels = {"parent": _metrics(parent), "at_64": _metrics(start), "origin": _metrics(anchor)}
    changes = {"origin_minus_parent": _mechanism(anchor - parent), "origin_minus_64": _mechanism(anchor - start)}
    end = x.get((SIZE, target))
    relative = {}
    if end is not None:
        levels["target"] = _metrics(end)
        changes["target_minus_parent"] = _mechanism(end - parent)
        changes["target_minus_origin"] = _mechanism(end - anchor)
        truth = _components(end)
        for method in ("primary", "own"):
            difference = abs(forecasts[method] - truth) - abs(hold - truth)
            relative[method] = {k: _estimate(v) for k, v in zip(COMPONENTS, difference.T, strict=True)}
    pairs = sum(b.documents == 2 for b in units)
    return Domain(
        sum(b.documents for b in units),
        pairs,
        len(units) - pairs,
        sum(b.target_bytes for b in units),
        levels,
        changes,
        {k: _metrics(v) for k, v in rates.items()},
        _projection(forecasts, end),
        relative,
    )


def _summary(data: dict[str, list[Block]], keys: list[Trial], origin: int, target: int) -> dict[str, Domain]:
    draws = {}
    for source, units in data.items():
        # Identical block draws and reduction shape even when verification adds a column.
        draws[source] = {
            key: _draws(source, [replace(b, bits=b.bits[i]) for b in units])[:, 0] for i, key in enumerate(keys) if units
        }
    domains = {s: _domain(units, draws[s], origin, target) for s, units in data.items()}
    if data["book"] and data["code"]:
        pooled = {k: (draws["book"][k] + draws["code"][k]) / 2 for k in keys}
        domains["book_code"] = _domain(data["book"] + data["code"], pooled, origin, target)
    else:
        domains["book_code"] = _domain([], {}, origin, target)
    return domains


def fit(
    root: Path,
    panels: dict[str, Panel],
    origin: int,
    target: int,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Estimate late exchange slopes from the fixed donor endpoints and a sealed D2048 prefix."""
    if origin not in ORIGINS or target not in TARGETS or target <= origin:
        raise ValueError("Select a later D2048 target for this origin")
    if not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Use a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Project exclusion requires the cross panel")
    keys = [(size, t) for size, end in DONORS.items() for t in (START, end)]
    keys.extend((SIZE, t) for t in (0, START, origin))
    if verify:
        keys.append((SIZE, target))
    models, digests = {}, {}
    data = {
        PANELS[tag][0]: _blocks(root, tag, panel, keys, models, digests, exclude_overlap)
        for tag, panel in panels.items()
    }
    pairs = {
        source: [b for b in units if b.documents == 2 and max(b.max_bridge_bytes) <= BRIDGE_LIMIT]
        for source, units in data.items()
    }
    return Result(
        origin,
        target,
        DONORS,
        {k: model.checkpoint for k, model in models.items()},
        digests,
        exclude_overlap,
        _summary(data, keys, origin, target),
        _summary(pairs, keys, origin, target),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--origin", type=int, choices=ORIGINS, required=True)
    parser.add_argument("--target", type=int, choices=TARGETS, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.origin,
        args.target,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
