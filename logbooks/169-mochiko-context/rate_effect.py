# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast learning-rate effects in the first 64 direct 262K updates.

    uv run python -m logbooks.169-mochiko-context.rate_effect --panel cross --recipient d1536

Use --verify to read both recipient treatments, including the first d1024
measurement. Half scales the MuonH, AdamH and Adam rates by 0.5. Focus
restores the global attention Q/K/V/O rate. Compare raw endpoints and
four-save weight means separately. Both use the same raw 65K parent.

Primary multiplies each smaller width's paired effect by the ratio of the
recipient to donor regular-rate short loss gap, then averages. The gap is
the mean absolute BPB difference between raw and mean across 4K, 64K and
16K where present. Recompute each ratio within source and document draw.
Constant averages the donor effects directly. Zero predicts no change.

Pool bytes within sources and average book and code equally. Pass requires
lower full BPB, higher G64 and at most .0005 higher BPB at each short cap.
Errors subtract measurements. Positive advantages favor primary on maximum
absolute error across all caps, G4 and G64. Intervals condition on the runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K

from .analysis import Estimate, _estimate, read_scores
from .chunk_effect import panel_paths
from .direct_transfer import Panel
from .long_books import DEFAULT_CAPS, HISTORY_GRID
from .matched_continuation import DIRECT_65K, offsets
from .opportunity_262 import _flops_per_update
from .paired_control import Trajectory, _read
from .pool_effect import Forecast, _forecast
from .repeat_262 import GROUPS, PANELS
from .temporal_mean import PILOT_WINDOW, RATE_PILOTS

DONORS = {"d1024": (), "d1536": ("d1024",), "d2048": ("d1024", "d1536")}
ARMS = ("half", "focus")
TARGET = PILOT_WINDOW[-1]
type Levels = dict[str, np.ndarray]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    donors: tuple[str, ...]
    mean_window: tuple[int, ...]
    matched_mean_window: tuple[int, ...]
    matched_over_full_flops: float
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    short_gap: dict[str, dict[str, Estimate]]
    scale: dict[str, dict[str, Estimate]]
    outcomes: dict[str, dict[str, dict[str, Forecast]]]


def _inputs(
    root: Path, panels: dict[str, Panel], recipient: str, verify: bool
) -> tuple[dict[str, dict[str, str]], dict[str, int], dict[str, dict[str, Levels]]]:
    checkpoints, documents, draws, token_counts = {}, {}, {}, {}
    for size in (*DONORS[recipient], recipient):
        steps = tuple(DIRECT_65K[size][1] + u for u in PILOT_WINDOW)
        additional: tuple[Trajectory, ...] = ()
        if size != recipient or verify:
            additional = tuple(Trajectory(arm, f"262x16{arm}", RATE_PILOTS[size, arm], steps) for arm in ARMS)
        draws[size] = {}
        for tag, panel in panels.items():
            source = PANELS[tag][0]
            identity, documents[source], draws[size][source] = _read(
                root, tag, panel, size, PILOT_WINDOW, offsets(size)[:4], additional=additional
            )
            if checkpoints.setdefault(size, identity) != identity:
                raise ValueError(f"Different checkpoints or mean metadata across sources for {size}")
            # _read checks each trajectory against its own parent and the pinned
            # corpus. Bind token counts across widths before pairing their draws.
            parent = read_scores(root / f"cg169-{tag}-{size}-65dir-a.jsonl")
            counts = {key: row.n_tokens for key, row in parent.items()}
            if token_counts.setdefault(source, counts) != counts:
                raise ValueError(f"Changed target token counts across widths in {tag}")
    return checkpoints, documents, draws


def _comparisons(
    metrics: tuple[str, ...],
    recipient: str,
    sources: tuple[str, ...],
    method: str,
    draws: dict[str, dict[str, Levels]],
    scales: dict[str, dict[str, np.ndarray]],
) -> dict[str, Forecast]:
    def change(size: str, source: str, arm: str, reference: str) -> np.ndarray:
        levels = draws[size][source]
        baseline = "parent" if reference == "parent" else f"{method}_{reference}"
        return levels[f"{method}_{arm}"] - levels[baseline]

    outcomes = {}
    # The shared reader calls regular 262K training "full". Reserve full
    # for the BPB column in this report.
    for arm, references in (
        ("full", ("matched", "parent")),
        ("half", ("full", "matched", "parent")),
        ("focus", ("full", "half", "matched", "parent")),
    ):
        for reference in references:
            evidence = []
            if reference in ("full", "half"):
                evidence = [
                    (change(size, source, arm, reference), scales[source][size][:, None])
                    for size in DONORS[recipient]
                    for source in sources
                ]
            actual = None
            if f"{method}_{arm}" in draws[recipient][sources[0]]:
                actual = np.mean([change(recipient, source, arm, reference) for source in sources], axis=0)
            if actual is not None or evidence:
                name = f"{arm}_minus_{reference}".replace("full", "regular")
                outcomes[name] = _forecast(metrics, evidence, actual)
    return outcomes


def compare(root: Path, panels: dict[str, Panel], recipient: str, *, verify: bool = False) -> Result:
    """Transfer treatment changes from all smaller trials on a single paired panel."""
    if not any(panels.keys() == set(group) for group in GROUPS.values()):
        raise ValueError("Select one complete panel")
    donors = DONORS[recipient]
    if not donors and not verify:
        raise ValueError("Use --verify to measure the first width")
    matched = offsets(recipient)[:4]
    short, long = (_flops_per_update(recipient, phase) for phase in (LCE_65K, LCE_262K))
    for t, u in zip(PILOT_WINDOW, matched, strict=True):
        if 2 * abs(u * short - t * long) > short:
            raise ValueError(f"65K update {u} is not the nearest FLOP match for 262K update {t}")
    checkpoints, documents, draws = _inputs(root, panels, recipient, verify)
    caps = DEFAULT_CAPS if "b262" in panels else HISTORY_GRID
    metrics = (*caps, "G4", "G64")
    short_caps = [caps.index(k) for k in ("4k", "16k", "64k") if k in caps]
    gaps, scales = {}, {}
    groups: dict[str, tuple[str, ...]] = {source: (source,) for source in documents}
    for source in documents:
        gaps[source], scales[source] = {}, {}
        for size, levels in draws.items():
            difference = levels[source]["raw_full"] - levels[source]["mean_full"]
            gaps[source][size] = abs(difference[:, short_caps]).mean(axis=1)
        for size in donors:
            if np.any(gaps[source][size] == 0):
                raise ValueError(f"Undefined regular-rate gap ratio for {size} on {source}")
            scales[source][size] = gaps[source][recipient] / gaps[source][size]
    if "code" in documents:
        groups["book_code"] = ("book", "code")
    outcomes = {
        name: {method: _comparisons(metrics, recipient, group, method, draws, scales) for method in ("raw", "mean")}
        for name, group in groups.items()
    }
    return Result(
        recipient,
        TARGET,
        donors,
        PILOT_WINDOW,
        matched,
        (matched[-1] * short) / (TARGET * long),
        checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        {s: {d: _estimate(x) for d, x in gap.items()} for s, gap in gaps.items()},
        {s: {d: _estimate(x) for d, x in scale.items()} for s, scale in scales.items()},
        outcomes,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=GROUPS, required=True)
    parser.add_argument("--recipient", choices=DONORS, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    panels = panel_paths(args.corpus_dir, args.panel)
    result = compare(args.root, panels, args.recipient, verify=args.verify)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
