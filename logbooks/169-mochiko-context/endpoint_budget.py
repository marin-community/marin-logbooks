# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare D2048 four-save means against common direct 65K and u1833 anchors.

    uv run python -m logbooks.169-mochiko-context.endpoint_budget --panel cross \
        --origin 512 --exclude-overlap --verify 1024 1833

Direct and boosted cutoffs are retrospective. For staged, retain the staged
minus direct offset at the origin on every paired document draw. Earliest
uses measured candidates through the origin and these frozen projections.
Only --verify reads later staged scores. Errors subtract observations.

Pool bytes within source. Both_sources requires both unpooled sources to
pass on the same draw. Relative to the direct parent require .0005 lower
full BPB, higher G64 and at most .0005 higher 4K, 16K and 64K BPB. Relative
to the direct endpoint allow .0005 higher BPB or lower G64. Worst penalty
is the signed maximum of those five endpoint costs before thresholding.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_corpus, _check_match, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _passes, _scores
from .direct_262 import LONG_TARGETS
from .direct_transfer import Panel
from .handoff_effect import BOOST, _treatment
from .handoff_mean import Scope
from .horizon_262 import _summary
from .long_books import HISTORY_GRID
from .mean_262 import WINDOWS
from .mean_doubling import SIZE
from .mean_horizon import _domains, _joint
from .pool_audit import overlapping_uid
from .pool_effect import Metrics
from .recipe_262 import _identity
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .risk_interleave import _draws
from .stop_262 import SIGNS
from .train import DIRECT_65K

STEPS = LONG_TARGETS[1:]
STEMS = {"direct": "dirmean", "boost": BOOST, "staged": "ihmean"}
type Summary = dict[str, Metrics]


@dataclass(frozen=True)
class Candidate:
    levels: Summary
    minus_parent: Summary
    minus_terminal: Summary
    worst_penalty: dict[str, Estimate]
    parent_guard: dict[str, Joint]
    noninferior: dict[str, Joint]
    joint: dict[str, Joint]


@dataclass(frozen=True)
class Result:
    origin: int
    tolerance: float
    windows: dict[int, tuple[int, ...]]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    parent: Summary
    measured: dict[str, dict[int, Candidate]]
    forecast: dict[int, Candidate]
    earliest: dict[str, int | None]
    verification: dict[int, Candidate]
    forecast_error: dict[int, Summary]


def _report(x: np.ndarray) -> Summary:
    return {k: _summary(v) for k, v in _domains(x).items()}


def _candidate(x: np.ndarray, parent: np.ndarray, terminal: np.ndarray) -> Candidate:
    guard = np.stack([_passes(v) for v in _domains(x - parent).values()])
    costs = {k: (v * SIGNS).max(axis=1) for k, v in _domains(x - terminal).items()}
    acceptable = np.stack(list(costs.values())) <= TOLERANCE
    costs["both_sources"] = np.maximum(costs["book"], costs["code"])
    return Candidate(
        _report(x),
        _report(x - parent),
        _report(x - terminal),
        {k: _estimate(v) for k, v in costs.items()},
        _joint(guard),
        _joint(acceptable),
        _joint(guard & acceptable),
    )


def _read(root: Path, panels: dict[str, Panel], staged: set[int], exclude_overlap: str | None):
    manifests, checkpoints, documents, draws = {}, {}, {}, {}
    parent = _checkpoint(*DIRECT_65K[SIZE])
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        prefix = f"cg169-{tag}-{SIZE}-"
        paths = {"parent": root / f"{prefix}65dir-a.jsonl"}
        ids = {"parent": parent}
        for arm, stem in STEMS.items():
            for t in STEPS:
                if arm == "staged" and t not in staged:
                    continue
                key = f"{arm}-{t}"
                path = paths[key] = root / f"{prefix}262x16{stem}-u{t}-a.jsonl"
                if arm == "boost":
                    ids[key], endpoint = _treatment(path, Scope.BOOST_GLOBAL, parent, ids[f"direct-{t}"])
                    if manifests.setdefault(parent, endpoint) != endpoint:
                        raise ValueError("Different 65K handoff manifests across boosted means")
                else:
                    ids[key] = _identity(path, arm, WINDOWS[SIZE, t], manifests)
        if checkpoints and ids != checkpoints:
            raise ValueError("Different checkpoint identities across sources")
        checkpoints = ids
        base = _scores(paths["parent"], panel, source, SIZE, parent)
        _check_corpus(panel.corpus, base, HISTORY_GRID, [source], 0)
        skip = None
        if tag == "project262" and exclude_overlap is not None:
            skip = overlapping_uid(panel.sha256, (r.uid for r in base.values()), exclude_overlap)
        documents[source] = sum(r.condition == "full" and r.uid != skip for r in base.values())
        if not documents[source]:
            raise ValueError("Exclusion would leave an empty panel")
        draws[source] = {}
        for arm, path in paths.items():
            data = base if arm == "parent" else _scores(path, panel, source, SIZE, ids[arm])
            _check_match(base, data)
            if any(r.n_tokens != base[k].n_tokens for k, r in data.items()):
                raise ValueError(f"Changed target token counts in {path}")
            # Source seed and sorted UIDs pair draws independently of the verification subset.
            draws[source][arm] = _draws(source, {k: r for k, r in data.items() if r.uid != skip})
    return checkpoints, documents, {k: np.stack([draws["book"][k], draws["code"][k]]) for k in checkpoints}


def fit(
    root: Path,
    panels: dict[str, Panel],
    origin: int = STEPS[0],
    *,
    verify: tuple[int, ...] = (),
    exclude_overlap: str | None = None,
) -> Result:
    """Freeze the staged projections and check only explicitly requested later means."""
    if not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Select a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Overlap exclusion requires project262")
    later = tuple(t for t in STEPS if t > origin)
    if origin not in STEPS[:-1] or len(set(verify)) != len(verify) or not set(verify) <= set(later):
        raise ValueError("Use a registered origin and distinct later verification steps")
    staged = {t for t in STEPS if t <= origin} | set(verify)
    ids, documents, draws = _read(root, panels, staged, exclude_overlap)
    parent, terminal = draws["parent"], draws[f"direct-{STEPS[-1]}"]
    measured = {
        arm: {t: _candidate(draws[f"{arm}-{t}"], parent, terminal) for t in STEPS if arm != "staged" or t <= origin}
        for arm in STEMS
    }
    offset = draws[f"staged-{origin}"] - draws[f"direct-{origin}"]
    predicted = {t: draws[f"direct-{t}"] + offset for t in later}
    forecast = {t: _candidate(x, parent, terminal) for t, x in predicted.items()}
    earliest = {}
    for arm, observed in measured.items():
        grid = observed | forecast if arm == "staged" else observed
        earliest[arm] = next((t for t in STEPS if grid[t].joint["both_sources"].passed), None)
    return Result(
        origin,
        TOLERANCE,
        {t: WINDOWS[SIZE, t] for t in STEPS},
        ids,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        exclude_overlap,
        _report(parent),
        measured,
        forecast,
        earliest,
        {t: _candidate(draws[f"staged-{t}"], parent, terminal) for t in verify},
        {t: _report(predicted[t] - draws[f"staged-{t}"]) for t in verify},
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--origin", type=int, choices=STEPS[:-1], default=STEPS[0])
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", type=int, nargs="+", choices=STEPS[1:], default=())
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.origin,
        verify=tuple(args.verify),
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
