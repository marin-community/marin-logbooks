# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Account for short loss in the native Qwen minus D2048 context-gain gap.

    uv run python -m logbooks.169-mochiko-context.relative_gain \
        --panel cross --target 512 --exclude-overlap

At each cap S is short BPB, G is S minus full BPB and R is G/S. Pool bits
and bytes within source. For book_code, average the two sources' BPBs
equally before forming ratios. Target byte counts describe coverage.

For each A_minus_B, S, G and R are differences. The short_loss_term is
(S_A - S_B)(R_A + R_B)/2 and the relative_gain_term is (R_A - R_B)(S_A + S_B)/2.
Together they recover the absolute BPB gain difference on each paired draw.
This identity describes the gap without assigning causal effects.

With --boost the treatment is the aggregate-scored boosted handoff mean.
Its four manifests must match the native mean's token-level score files.
Fraction_closed uses G64 and relative_fraction_closed uses R at 64K. Each
divides treatment improvement by Qwen minus parent, only when that gap
exceeds 1e-12 on the point and every paired draw.

Guard_16k tests treatment minus parent BPB <= .0005. Joint also guards 4K
and 64K and requires lower full BPB and higher G64. Both_sources requires
simultaneous passes on books and code. Intervals resample documents within
source conditional on the three models. They exclude training uncertainty.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_corpus, _check_match, _estimate, read_scores
from .attribution import token_rows
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_262 import DIRECT_END
from .direct_transfer import Panel
from .handoff_effect import BOOST, _treatment
from .handoff_mean import Scope
from .joint_quality import CAPS, GAP_FLOOR, GUARDS, ROLES, Joint, _joint, _outcome
from .matched_continuation import DIRECT_65K
from .mean_262 import WINDOWS
from .mean_transfer import _mean_id
from .mrcr_replication import QWEN, QWEN_REVISION
from .policy_comparison import _ordered_models
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .swap_attribution import TARGETS, _paths
from .temporal_mean import _source_paths

PAIRS = (("qwen", "parent"), ("qwen", "treatment"), ("treatment", "parent"))
type Curve = dict[str, dict[str, Estimate]]


@dataclass(frozen=True)
class Outcome:
    documents: int
    target_bytes: int
    full: dict[str, Estimate]
    caps: dict[str, Curve]
    guard_16k: Joint
    joint: Joint
    positive_gap_fraction: float
    fraction_closed: Estimate | None
    relative_positive_gap_fraction: float
    relative_fraction_closed: Estimate | None


@dataclass(frozen=True)
class Result:
    target: int
    mean_window: tuple[int, ...]
    checkpoints: dict[str, str]
    panels: dict[str, str]
    exclude_overlap: str | None
    tolerance: float
    outcomes: dict[str, Outcome]
    both_sources_16k: Joint
    both_sources: Joint


def _paired(values: np.ndarray) -> dict[str, np.ndarray]:
    levels = dict(zip(ROLES, values.T, strict=True))
    return levels | {f"{a}_minus_{b}": levels[a] - levels[b] for a, b in PAIRS}


def _curve(short: np.ndarray, gain: np.ndarray) -> Curve:
    if not np.all(short > 0):
        raise ValueError("Fractional gain requires positive short BPB on every paired draw")
    s, g, r = map(_paired, (short, gain, gain / short))
    result = {k: dict(S=_estimate(s[k]), G=_estimate(g[k]), R=_estimate(r[k])) for k in s}
    for a, b in PAIRS:
        key = f"{a}_minus_{b}"
        loss_term = s[key] * (r[a] + r[b]) / 2
        relative_term = r[key] * (s[a] + s[b]) / 2
        if not np.allclose(loss_term + relative_term, g[key], atol=1e-12, rtol=1e-12):
            raise ArithmeticError("Symmetric terms did not recover the paired absolute gain gap")
        result[key].update(short_loss_term=_estimate(loss_term), relative_gain_term=_estimate(relative_term))
    return result


def _read(root: Path, panels: dict[str, Panel], target: int, exclude_overlap: str | None, boost: bool):
    paths = [(p.corpus, *(orig for orig, _ in _paths(root, tag, target))) for tag, p in panels.items()]
    _, _, qwen = _ordered_models(paths, "ctx262k")
    if qwen[:2] != ("2B", f"{QWEN}@{QWEN_REVISION}") or qwen[3:] != ("qwen", None, None, None, None, 0.0, 0.0, None):
        raise ValueError("Expected pinned Qwen3.5-2B Base with native attention")

    name, start = DIRECT_65K["d2048"]
    parent = _checkpoint(name, start)
    steps = [start + t for t in WINDOWS["d2048", target]]
    sources = _source_paths(_checkpoint(f"grug/{DIRECT_END}", steps[-1]), steps)
    mean = _mean_id(paths[0][2], list(sources))
    models = {"parent": parent, "uniform_mean" if boost else "treatment": mean, "qwen": qwen[1]}
    files = [{}, {}, {}]
    for (tag, panel), (_, first, last, reference) in zip(panels.items(), paths, strict=True):
        source = PANELS[tag][0]
        a = _scores(first, panel, source, "d2048", parent)
        candidates = [_scores(last, panel, source, "d2048", mean)]
        if boost:
            path = root / f"cg169-{tag}-d2048-262x16{BOOST}-u{target}-a.jsonl"
            identity, _ = _treatment(path, Scope.BOOST_GLOBAL, parent, mean)
            if models.setdefault("treatment", identity) != identity:
                raise ValueError("Different boosted handoff manifests across sources")
            candidates.append(_scores(path, panel, source, "d2048", identity))
        q = read_scores(reference)
        for candidate in candidates:
            _check_match(a, candidate)
            if any(row.n_tokens != candidate[key].n_tokens for key, row in a.items()):
                raise ValueError("Different Mochiko target token counts")
        _check_match(a, q)
        # Only native token losses enter this comparison, even in conditional-score files.
        for path in (first, last, reference):
            token_rows(path)
        caps = {s.condition for s in a.values()} - {"full"}
        if not set(GUARDS) <= caps <= set(CAPS):
            raise ValueError("Need 4K, 16K, 64K and full controls")
        _check_corpus(panel.corpus, a, sorted(caps), [source], 0)
        skip = None
        if exclude_overlap is not None and tag == "project262":
            skip = overlapping_uid(panel.sha256, (s.uid for s in a.values()), exclude_overlap)
            if not any(s.uid != skip for s in a.values()):
                raise ValueError("Exclusion would empty the project panel")
        for joined, rows in zip(files, (a, candidates[-1], q), strict=True):
            joined.update({k: row for k, row in rows.items() if row.uid != skip})
    return models, files


def compare(
    root: Path, panels: dict[str, Panel], target: int, *, exclude_overlap: str | None = None, boost: bool = False
) -> Result:
    """Estimate native levels and symmetric paired changes for one registered panel."""
    if target not in TARGETS or not any(panels.keys() == set(GROUPS[p]) for p in PANELS_USED):
        raise ValueError("Expected cross or fresh and a registered D2048 mean")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Only cross contains the audited project")
    models, files = _read(root, panels, target, exclude_overlap, boost)
    base = files[0]
    caps = [cap for cap in CAPS if any(s.condition == cap for s in base.values())]
    samples = _samples(base, ["book", "code"], caps, files)
    # Match joint_quality's order of operations, including within bootstrap draws.
    for cap in caps:
        key = f"G{cap[:-1]}"
        for source in ("book", "code"):
            samples[source][key] = samples[source][cap] - samples[source]["full"]
        samples["book_code"][key] = (samples["book"][key] + samples["code"][key]) / 2
    outcomes, slack, passed, margin = {}, {}, {}, {}
    for source, views in samples.items():
        sizes = [s.n_bytes for s in base.values() if s.condition == "full" and source in (s.source, "book_code")]
        full = views["full"]
        quality, passed[source], margin[source] = _outcome(len(sizes), views)
        curves = {cap: _curve(views[cap], views[f"G{cap[:-1]}"]) for cap in caps}
        relative = _paired(views["G64"] / views["64k"])
        initial = relative["qwen_minus_parent"]
        positive = initial > GAP_FLOOR
        slack[source] = TOLERANCE - (views["16k"][:, 1] - views["16k"][:, 0])
        outcomes[source] = Outcome(
            len(sizes),
            sum(sizes),
            {k: _estimate(x) for k, x in _paired(full).items()},
            curves,
            _joint(slack[source] >= 0, slack[source]),
            quality.joint,
            quality.positive_gap_fraction,
            quality.fraction_closed,
            float(positive[1:].mean()),
            _estimate(relative["treatment_minus_parent"] / initial) if positive.all() else None,
        )
    both = np.minimum(slack["book"], slack["code"])
    return Result(
        target,
        WINDOWS["d2048", target],
        models,
        {tag: p.sha256 for tag, p in panels.items()},
        exclude_overlap,
        TOLERANCE,
        outcomes,
        _joint(both >= 0, both),
        _joint(passed["book"] & passed["code"], np.minimum(margin["book"], margin["code"])),
    )


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", required=True, choices=PANELS_USED)
    parser.add_argument("--target", type=int, choices=TARGETS, required=True)
    parser.add_argument("--boost", action="store_true", help="Compare the 1.5x global projection handoff to its parent")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args(argv)
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.target,
        exclude_overlap=args.exclude_overlap,
        boost=args.boost,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
