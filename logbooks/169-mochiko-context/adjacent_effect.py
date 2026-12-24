# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict native BPB effects on the adjacent target of each original document.

    uv run python -m logbooks.169-mochiko-context.adjacent_effect --panel cross --exclude-overlap

Copy the original target's paired changes. Zero predicts no effect. Only
--verify opens adjacent scores. The additional scaled comparator requires
the measured adjacent parent and multiplies all effects by the adjacent to
original full parent BPB ratio per source and draw. Errors subtract actuals.

Pool target bytes within source, then average sources equally. The same
document resamples pair targets, caps and models. The texts and byte weights
change, so this checks transfer within the same documents. It cannot provide
an independent document replication. G64 gaps subtract Mochiko from Qwen.
Fraction closed requires a positive gap above 1e-12 at the point and in all
4000 draws. Each comparison names its treatment and parent in that order.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .adjacent import HISTORY_GRID, SOURCES, adjacent_examples
from .analysis import Estimate, _check_match, _estimate, read_scores
from .attribution import token_rows
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .corpus import Example
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_transfer import Panel
from .exchange_gap import _read as _examples
from .handoff_effect import BOOST, _treatment
from .handoff_mean import Scope
from .horizon_262 import METRICS, _summary
from .joint_quality import GUARDS, Joint, Outcome, _joint, _outcome
from .mean_horizon import Metrics, _domains
from .mean_ladder import _paths
from .mean_transfer import _mean_id
from .mrcr_replication import QWEN, QWEN_REVISION
from .policy_comparison import _identity
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .prefix_swap import _hash
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .switch_transfer import Error, _errors
from .train import DIRECT_65K

SIZE = "d2048"
TARGET = 1833
PAIRS = (("ordinary", "parent"), ("boost", "parent"), ("boost", "ordinary"))
CONTRASTS = (*PAIRS, ("qwen", "parent"), ("qwen", "ordinary"), ("qwen", "boost"))
type Draws = dict[str, np.ndarray]


@dataclass(frozen=True)
class Target:
    panels: dict[str, str]
    target_bytes: dict[str, int]
    outcomes: dict[str, dict[str, Outcome]]
    both_sources: dict[str, Joint]


@dataclass(frozen=True)
class Replication:
    new_minus_old: dict[str, Metrics]
    scaled: dict[str, Metrics] | None
    errors: dict[str, dict[str, Error]]


@dataclass(frozen=True)
class Verification:
    adjacent: Target
    parent_full_ratio: dict[str, Estimate] | None
    comparisons: dict[str, Replication]


@dataclass(frozen=True)
class Result:
    checkpoints: dict[str, str]
    exclude_overlap: str | None
    tolerance: float
    original: Target
    forecast: dict[str, dict[str, dict[str, Metrics]]]
    verification: Verification | None


def _validate(rows: Scores, examples: list[Example], caps: tuple[str, ...]) -> None:
    """Check every prompt and target byte against the in-memory panel."""
    if len(rows) != len(examples) * len(caps) or len({ex.uid for ex in examples}) != len(examples):
        raise ValueError("Expected one complete score grid per document")
    for ex in examples:
        target = _hash(ex.target), len(ex.target.encode()), ex.distance, ex.needles
        for cap in caps:
            row = rows.get((ex.source, ex.uid, cap))
            if row is None or row.target != target or row.prompt_hash != _hash(ex.prompts[cap]):
                raise ValueError("Prompt, target or document differs from the expected panel")


def _files(prefix: Path, panel: Panel, source: str, checkpoints: dict[str, str]) -> dict[str, Scores]:
    paths = {
        "parent": Path(f"{prefix}-{SIZE}-65dir-a.jsonl"),
        "ordinary": Path(f"{prefix}-{SIZE}-262x16dirmean-u{TARGET}-a.jsonl"),
        "boost": Path(f"{prefix}-{SIZE}-262x16{BOOST}-u{TARGET}-a.jsonl"),
        "qwen": Path(f"{prefix}-q2b-tok.jsonl"),
    }
    parent = _checkpoint(*DIRECT_65K[SIZE])
    mean = _mean_id(paths["ordinary"], _paths(SIZE, TARGET))
    boost, _ = _treatment(paths["boost"], Scope.BOOST_GLOBAL, parent, mean)
    qwen = _identity(paths["qwen"], "qwen")
    if qwen[:2] != ("2B", f"{QWEN}@{QWEN_REVISION}") or qwen[3:] != ("qwen", None, None, None, None, 0.0, 0.0, None):
        raise ValueError("Expected native Qwen3.5-2B Base at the pinned revision")
    ids = {"parent": parent, "ordinary": mean, "boost": boost, "qwen": qwen[1]}
    if checkpoints and ids != checkpoints:
        raise ValueError("Checkpoint manifests differ across sources or targets")
    checkpoints.update(ids)
    files = {k: _scores(path, panel, source, SIZE, ids[k]) for k, path in paths.items() if k != "qwen"}
    files["qwen"] = read_scores(paths["qwen"])
    token_rows(paths["qwen"])
    base = files["parent"]
    for arm, data in files.items():
        _check_match(base, data)
        if arm != "qwen" and any(row.n_tokens != base[key].n_tokens for key, row in data.items()):
            raise ValueError("Different Mochiko target token counts")
    return files


def _read(
    root: Path,
    panels: dict[str, Panel],
    checkpoints: dict[str, str],
    exclude_overlap: str | None,
    *,
    adjacent: bool,
) -> tuple[Target, Draws, dict[str, set[str]]]:
    hashes, members, sizes, samples = {}, {}, {}, {}
    caps = (*GUARDS, "full") if adjacent else HISTORY_GRID
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        digest, examples = _examples(panel.corpus)
        if digest != panel.sha256:
            raise ValueError("Original panel digest mismatch")
        if adjacent:
            digest, examples = adjacent_examples(examples)
        hashes[tag] = digest
        prefix = root / f"cg169-{'adj' if adjacent else ''}{tag}"
        files = _files(prefix, Panel(panel.corpus, digest), source, checkpoints)
        _validate(files["parent"], examples, caps)
        if tag == "project262" and exclude_overlap is not None:
            skip = overlapping_uid(panel.sha256, (ex.uid for ex in examples), exclude_overlap)
            files = {k: {i: r for i, r in rows.items() if r.uid != skip} for k, rows in files.items()}
        base = files["parent"]
        members[source] = {r.uid for r in base.values()}
        if not members[source]:
            raise ValueError("Exclusion would empty the panel")
        sizes[source] = sum(r.n_bytes for r in base.values() if r.condition == "full")
        # Sorted UIDs and source-specific seeds pair the counts, while each
        # target supplies its own byte denominator on each resample.
        views = _samples(base, [source], list(GUARDS), list(files.values()))[source]
        views["G64"] = views["64k"] - views["full"]
        samples[source] = {k: np.column_stack([views[m][:, i] for m in METRICS]) for i, k in enumerate(files)}

    draws = {k: np.stack([samples[source][k] for source in SOURCES]) for k in checkpoints}
    counts = {source: len(ids) for source, ids in members.items()}
    counts["book_code"] = sum(counts.values())
    sizes["book_code"] = sum(sizes.values())
    outcomes, both = {}, {}
    for a, b in PAIRS:
        name = f"{a}_minus_{b}"
        outcomes[name], passed, margin = {}, {}, {}
        for source, values in _domains(np.stack([draws[b], draws[a], draws["qwen"]], axis=-1)).items():
            views = {key: values[:, i] for i, key in enumerate(METRICS)}
            outcomes[name][source], passed[source], margin[source] = _outcome(counts[source], views)
        both[name] = _joint(passed["book"] & passed["code"], np.minimum(margin["book"], margin["code"]))
    return Target(hashes, sizes, outcomes, both), draws, members


def _report(values: np.ndarray) -> dict[str, Metrics]:
    return {k: _summary(x) for k, x in _domains(values).items()}


def fit(
    root: Path,
    panels: dict[str, Panel],
    *,
    exclude_overlap: str | None = None,
    verify: bool = False,
) -> Result:
    """Copy original effects and optionally test them on the same documents' adjacent targets."""
    if not any(panels.keys() == set(GROUPS[g]) for g in PANELS_USED):
        raise ValueError("Supply one complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    checkpoints = {}
    original, old, ids = _read(root, panels, checkpoints, exclude_overlap, adjacent=False)
    changes = {f"{a}_minus_{b}": old[a] - old[b] for a, b in CONTRASTS}
    predictions = {key: {"copy": x, "zero": np.zeros_like(x)} for key, x in changes.items()}
    forecast = {k: {method: _report(x) for method, x in p.items()} for k, p in predictions.items()}
    verification = None
    if verify:
        adjacent, new, new_ids = _read(root, panels, checkpoints, exclude_overlap, adjacent=True)
        if new_ids != ids:
            raise ValueError("Adjacent evaluation changed the document cohort")
        full = METRICS.index("full")
        reference = old["parent"][:, :, full]
        ratios, scale = None, None
        if np.all(reference > 0):
            scale = new["parent"][:, :, full] / reference
            ratios = {source: _estimate(scale[i]) for i, source in enumerate(SOURCES)}
        comparisons = {}
        for a, b in CONTRASTS:
            key = f"{a}_minus_{b}"
            actual = new[a] - new[b]
            methods = predictions[key].copy()
            scaled = None
            if scale is not None:
                methods["scaled"] = changes[key] * scale[..., None]
                scaled = _report(methods["scaled"])
            comparisons[key] = Replication(_report(actual - changes[key]), scaled, _errors(methods, actual, "copy"))
        verification = Verification(adjacent, ratios, comparisons)
    return Result(checkpoints, exclude_overlap, TOLERANCE, original, forecast, verification)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        exclude_overlap=args.exclude_overlap,
        verify=args.verify,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
