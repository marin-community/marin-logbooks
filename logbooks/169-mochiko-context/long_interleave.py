# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast longer three-in-four training from a 64-update trial at the same width.

    uv run python -m logbooks.169-mochiko-context.long_interleave \
        --panel cross --recipient d768 --exclude-overlap

The direct full-history reference is measured through the target. Primary adds
the 64-update periodic-minus-full difference to that reference, separately
for raw endpoints and uniform four-save means. Half uses half the difference.
Zero holds the full-history reference. Local log-interpolates raw direct losses
at 0.75 times the target between the final two saves, transferring the resulting
absolute change to the uniform mean too. The continuous 0.75 clock approximates
the integer count of full batches when the endpoint is not divisible by four.

Only --verify opens longthree scores. Native bits from conditional aliases are
valid. Pool bytes within sources and weight books and code equally. Noninferior
requires no more than .0005 added BPB at each cap and no more than .0005 lost
G64. Use both_sources to require both domains on the same paired document draw.
Errors subtract observations. Negative primary-minus-method differences favor
primary on maximum absolute error. Intervals condition on these training runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import _check_corpus, _check_match
from .chunk_boundary import CUT_PERIODIC_PILOTS, LONG_CUT_PILOTS, long_cut_saves
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_262 import DIRECT_END, PILOTS, _at
from .direct_transfer import Panel
from .horizon_262 import METRICS, _summary
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_horizon import Comparison, Errors, Metrics, _compare, _domains, _errors
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import PILOT_WINDOW
from .train import DIRECT_65K

PERIOD = 4


@dataclass(frozen=True)
class Estimate:
    levels: dict[str, Metrics]
    minus_full: Comparison


@dataclass(frozen=True)
class Outcome:
    forecast: dict[str, Estimate]
    actual: Estimate | None
    errors: dict[str, Errors]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    full_batches: int
    effective_updates: float
    mean_window: tuple[int, ...]
    short_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    raw: Outcome
    mean: Outcome


def _inputs(size: str, window: tuple[int, ...], verify: bool):
    start = DIRECT_65K[size][1]
    runs = [
        ("full64", "dir", PILOTS[size], PILOT_WINDOW),
        ("three64", "cutperiod4", CUT_PERIODIC_PILOTS[size, PERIOD], PILOT_WINDOW),
        ("full", "dir", PILOTS[size], window),
    ]
    if window[-2] != PILOT_WINDOW[-1]:
        runs.append(("previous", "dir", PILOTS[size], (window[-2],)))
    if verify:
        runs.append(("long", "longthree", LONG_CUT_PILOTS[size], window))
    for arm, label, pilot, steps in runs:
        paths = []
        for t in steps:
            run = DIRECT_END if label == "dir" and size == "d2048" and t > 128 else pilot
            paths.append(_checkpoint(f"grug/{run}", start + t))
        for suffix in ("", "mean") if len(steps) > 1 else ("",):
            yield arm + suffix, f"262x16{label}{suffix}-u{steps[-1]}-a.jsonl", paths if suffix else paths[-1:]


def _identity(path: Path, paths: list[str], manifests: dict[str, Endpoint]) -> str:
    if len(paths) == 1:
        return paths[0]
    identity = _mean_id(path, paths)
    with path.open() as rows:
        for item in json.loads(next(rows))["temporal_sources"]:
            endpoint = Endpoint(**item)
            if manifests.setdefault(endpoint.path, endpoint) != endpoint:
                raise ValueError(f"Changed checkpoint across overlapping means in {path}")
    return identity


def _read(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    window: tuple[int, ...],
    verify: bool,
    exclude_overlap: str | None,
) -> tuple[dict[str, str], dict[str, int], dict[str, np.ndarray]]:
    identities, documents, draws = {}, {}, {}
    manifests: dict[str, Endpoint] = {}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        draws[source] = {}
        reference = None
        for key, filename, paths in _inputs(size, window, verify):
            path = root / f"cg169-{tag}-{size}-{filename}"
            identity = _identity(path, paths, manifests)
            if identities.setdefault(key, identity) != identity:
                raise ValueError(f"Different checkpoint manifests across domains for {key}")
            data = _scores(path, panel, source, size, identity)
            if reference is None:
                _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                reference = data
            else:
                _check_match(reference, data)
                if any(row.n_tokens != reference[k].n_tokens for k, row in data.items()):
                    raise ValueError(f"Changed target token counts in {path}")
            if tag == "project262" and exclude_overlap is not None:
                skip = overlapping_uid(panel.sha256, (r.uid for r in data.values()), exclude_overlap)
                data = {k: r for k, r in data.items() if r.uid != skip}
                if not data:
                    raise ValueError("Exclusion would leave an empty project panel")
            documents[source] = sum(row.condition == "full" for row in data.values())
            # Identical UID order and source-specific seeds pair every reduction.
            views = _samples(data, [source], list(METRICS[:3]), [data])[source]
            views["G64"] = views["64k"] - views["full"]
            draws[source][key] = np.column_stack([views[m] for m in METRICS])
    return identities, documents, {k: np.stack([draws["book"][k], draws["code"][k]]) for k in identities}


def _outcome(draws: dict[str, np.ndarray], suffix: str, local: np.ndarray) -> Outcome:
    full = draws["full" + suffix]
    gap = draws["three64" + suffix] - draws["full64" + suffix]
    predictions = {"primary": full + gap, "half": full + 0.5 * gap, "local": full + local, "zero": full}

    def report(levels: np.ndarray) -> Estimate:
        return Estimate({k: _summary(x) for k, x in _domains(levels).items()}, _compare(levels - full))

    forecast = {k: report(levels) for k, levels in predictions.items()}
    actual = draws.get("long" + suffix)
    if actual is None:
        return Outcome(forecast, None, {})
    return Outcome(forecast, report(actual), _errors(predictions, actual, "primary"))


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    *,
    verify: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Predict the registered endpoint with no intermediate long-arm observations."""
    if recipient not in LONG_CUT_PILOTS or not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Use a registered pilot and a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires project262")
    window = long_cut_saves(recipient)[-4:]
    previous, target = window[-2:]
    ids, documents, draws = _read(root, panels, recipient, window, verify, exclude_overlap)
    effective = target * (PERIOD - 1) / PERIOD
    direct = {previous: draws.get("previous", draws["full64"]), target: draws["full"]}
    shift = _at(direct, effective) - draws["full"]
    return Result(
        recipient,
        target,
        target - (target + PERIOD - 1) // PERIOD,
        effective,
        window,
        PILOT_WINDOW,
        ids,
        {tag: p.sha256 for tag, p in panels.items()},
        documents,
        exclude_overlap,
        _outcome(draws, "", shift),
        _outcome(draws, "mean", shift),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=LONG_CUT_PILOTS, required=True)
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
