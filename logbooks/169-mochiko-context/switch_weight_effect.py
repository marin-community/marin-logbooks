# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Predict the effect of halving the last save's weight on the delayed switch.

    uv run python -m logbooks.169-mochiko-context.switch_weight_effect --size d1536 --policy scaled

Forecast from two uniform means on the same documents. Only --verify opens
reweighted scores. The causal contrast changes the final training segment
with identical averaging weights. The operational contrast keeps the original
uniform 65K control as reference. Report costs at 4K, 16K and 64K separately
for books and projects. Resample paired documents across all four models.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunk_effect import panel_paths
from .direct_transfer import Panel
from .mean_horizon import Comparison, _compare
from .repeat_262 import GROUPS
from .switch_transfer import POLICIES, WIDTHS, Error, _errors, _panel_levels
from .switch_weight import WEIGHTS


@dataclass(frozen=True)
class Result:
    size: str
    policy: str
    panels: dict[str, str]
    exclude_overlap: str | None
    identities: dict[str, str]
    forecast: dict[str, Comparison]
    actual: dict[str, Comparison]
    errors: dict[str, dict[str, Error]]


def fit(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    policy: str,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Compare a linear forecast to holding the uniform effect and predicting zero."""
    if size not in WIDTHS or policy not in POLICIES:
        raise ValueError("Unknown width or policy")
    tags = next((tags for tags in (GROUPS["cross"], GROUPS["fresh"]) if panels.keys() == set(tags)), None)
    if tags is None:
        raise ValueError("Supply both sources of one panel")
    identities = {}
    levels = np.stack(
        [
            _panel_levels(root, tag, panels[tag], [(size, policy)], identities, exclude_overlap, weighted=verify)
            for tag in tags
        ],
        axis=1,
    )
    control, switch = levels[:2]
    delta = switch - control
    predictions = {
        "half": delta * (len(WEIGHTS) * WEIGHTS[-1]),
        "uniform": delta,
        "zero": np.zeros_like(delta),
    }
    actual = {}
    errors = {}
    if verify:
        light_control, light_switch = levels[2:]
        effect = light_switch - light_control
        actual = {
            "switch_vs_reweighted_control": _compare(effect),
            "switch_vs_uniform_control": _compare(light_switch - control),
            "change_in_control": _compare(light_control - control),
            "change_in_switch": _compare(light_switch - switch),
            "change_in_effect": _compare(effect - delta),
        }
        errors = _errors(predictions, effect, "half")
    return Result(
        size,
        policy,
        {tag: panels[tag].sha256 for tag in tags},
        exclude_overlap,
        identities,
        {k: _compare(v) for k, v in predictions.items()},
        actual,
        errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--size", choices=WIDTHS, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--panel", choices=("cross", "fresh"), default="cross")
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.size,
        args.policy,
        verify=args.verify,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
