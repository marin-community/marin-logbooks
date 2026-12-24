# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare 65K half-stride and full-session AgenticBPB on common tool calls.

    uv run python -m logbooks.169-mochiko-context.agent_extension \
        PARENT MEAN128 MEAN1833 --qwen QWEN --prior-parent OLD65 --prior-qwen OLDQ

Supply one direct or staged D2048 parent followed by any means on that branch.
The cohort starts with 65536 completed tokens in BOTH tokenizations before
the argument. The baseline sees between about half and one 65K window per
target. The 262K view sees the complete preceding session. G64 is 65K minus
full BPB. Tool argument bytes match across models, token boundaries can differ.
Loss is in bits. Repositories are resampled jointly across every arm and cap.

The primary estimate pools bytes. Sensitivities weight repositories equally,
omit the repository with most eligible bytes, or require 98304 history tokens.
Deltas subtract the earlier arm in argument order, with Qwen always treated
as a reference. Prior diagnostics compare new minus old 65K losses without
rounding or replacing any observations.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from .agent_long import BRANCHES, CAPS, COHORT, MIN_HISTORY, QWEN, mean_paths, parent_path
from .agent_report import Calls, paired_repositories
from .agent_score import PANEL_DIGEST
from .analysis import Estimate, _estimate, attention_settings
from .interpolate import Endpoint
from .long_interleave import _identity
from .matched_exposure import INHERITED

DEEP = 98_304
PUBLIC = (495, 66, 16_386, 6_968_299)
type Sessions = dict[str, Calls]


@dataclass(frozen=True)
class Scores:
    branch: str
    name: str
    checkpoint: str
    calls: Sessions
    lengths: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class Metrics:
    bpb_65k: Estimate
    bpb_full: Estimate
    g64: Estimate


@dataclass(frozen=True)
class Report:
    start: int
    sessions: int
    repos: int
    calls: int
    bytes: int
    levels: dict[str, Metrics]
    deltas: dict[str, Metrics]


@dataclass(frozen=True)
class Repository:
    calls: int
    bytes: int
    bits: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class Drift:
    calls: int
    bytes: int
    changed_calls: int
    delta_bpb: float
    absolute_bits_per_byte: float
    max_abs_call_bits: float


@dataclass(frozen=True)
class Result:
    branch: str
    dataset_hash: str
    checkpoints: dict[str, str]
    primary: Report
    equal_repo: Report
    without_largest: Report
    largest_repo: int
    history_98304: Report | None
    repositories: dict[int, Repository]
    cap_drift: dict[str, dict[str, Drift]]


def _model(path: Path, row: dict, manifests: dict[str, Endpoint]) -> tuple[str, str, str]:
    if row["checkpoint"] == QWEN:
        return "qwen", "qwen", QWEN
    for branch, steps in BRANCHES.items():
        if row["checkpoint"] == parent_path(branch):
            return branch, "parent", row["checkpoint"]
        for t in steps:
            paths = mean_paths(branch, t)
            if tuple(r["path"] for r in row.get("temporal_sources", ())) == paths:
                return branch, f"u{t}", _identity(path, list(paths), manifests)
    raise ValueError(f"Unregistered parent or temporal mean in {path}")


def read(path: Path, manifests: dict[str, Endpoint], *, prior: bool = False) -> Scores:
    """Validate the paired caps or the 65K cap of a complete original panel."""
    with path.open() as stream:
        rows = [r for r in map(json.loads, stream) if not prior or r["condition"] == "65k"]
    if not rows:
        raise ValueError(f"No argument scores in {path}")
    branch, name, checkpoint = _model(path, rows[0], manifests)
    if prior and name not in ("qwen", "parent"):
        raise ValueError("Prior cap diagnostics require the original parent or Qwen")
    size = "2B" if name == "qwen" else "d2048"
    attention = ("ctx65k", *INHERITED[1:]) if prior else INHERITED
    if name == "qwen":
        attention = ("qwen", None, None, None, None, 0.0, 0.0, None)
    caps = ("65k",) if prior else ("65k", "262k")
    sessions = defaultdict(dict)
    for row in rows:
        uid, cap = row["uid"], row["condition"]
        if (
            row["source"] != "argument"
            or row["dataset_hash"] != PANEL_DIGEST
            or row["checkpoint"] != checkpoint
            or row["size"] != size
            or attention_settings(row) != attention
            or row.get("query_adapter") is not None
            or not 0 <= row["max_logit_change"] <= 0.001
        ):
            raise ValueError(f"Changed panel, model, attention or causal probe in {path}")
        if cap not in caps or cap in sessions[uid]:
            raise ValueError(f"Unexpected or duplicate cap in {path}")
        if not prior and (
            row["stride"] != CAPS[cap] // 2
            or row["min_common_history"] != MIN_HISTORY
            or row["causal_probe_cap"] != MIN_HISTORY
        ):
            raise ValueError(f"Changed scoring windows or selection in {path}")
        sessions[uid][cap] = row

    calls, lengths = {}, {}
    for uid, views in sorted(sessions.items()):
        if views.keys() != set(caps):
            raise ValueError(f"Missing cap in {path}")
        row = views["65k"]
        fields = ("repo", "common_history", "call_bytes", "tokens", "argument_tokens")
        if any(row[k] != view[k] for view in views.values() for k in fields):
            raise ValueError(f"Misaligned calls across caps in {path}")
        sizes, history = tuple(row["call_bytes"]), tuple(row["common_history"])
        bits = np.asarray([views[c]["call_bits"] for c in caps], dtype=float).T
        if (
            bits.shape != (len(sizes), len(caps))
            or not np.isfinite(bits).all()
            or np.any(bits < 0)
            or len(history) != len(sizes)
            or any(type(n) is not int or n <= 0 for n in sizes)
            or any(type(n) is not int or not 0 <= n <= row["tokens"] for n in history)
            or not 0 <= row["argument_tokens"] <= row["tokens"]
            or (not prior and not MIN_HISTORY < row["tokens"] <= CAPS["262k"])
        ):
            raise ValueError(f"Invalid calls or token counts in {path}")
        calls[uid] = Calls(row["repo"], history, sizes, bits)
        lengths[uid] = row["tokens"], row["argument_tokens"]
    if prior:
        totals = (
            len(calls),
            len({x.repo for x in calls.values()}),
            sum(len(x.sizes) for x in calls.values()),
            sum(sum(x.sizes) for x in calls.values()),
        )
        if totals != PUBLIC:
            raise ValueError(f"Incomplete prior public set {totals}")
        calls = {k: c for k, c in calls.items() if max(c.history, default=-1) >= MIN_HISTORY}
        lengths = {k: lengths[k] for k in calls}
    if len(calls) != COHORT[0] or any(max(x.history, default=-1) < MIN_HISTORY for x in calls.values()):
        raise ValueError(f"Expected the selected long sessions in {path}")
    return Scores(branch, name, checkpoint, calls, lengths)


def paired_totals(runs: dict[str, Scores]) -> dict[int, Repository]:
    """Check all call boundaries, then pool eligible 65K and full bits per repository."""
    reference = next(iter(runs.values()))
    lengths = {}
    for run in runs.values():
        tokenizer = "qwen" if run.branch == "qwen" else "mochiko"
        if run.calls.keys() != reference.calls.keys() or lengths.setdefault(tokenizer, run.lengths) != run.lengths:
            raise ValueError("Mismatched sessions or tokenization")
    groups = defaultdict(list)
    for uid, row in reference.calls.items():
        for run in runs.values():
            other = run.calls[uid]
            if (row.repo, row.history, row.sizes) != (other.repo, other.history, other.sizes):
                raise ValueError("Changed arguments or history")
        groups[row.repo].append(uid)
    results = {}
    for repo, sessions in sorted(groups.items()):
        masks = {uid: np.asarray(reference.calls[uid].history) >= MIN_HISTORY for uid in sessions}
        count = sum(int(mask.sum()) for mask in masks.values())
        size = sum(int(np.asarray(reference.calls[k].sizes)[mask].sum()) for k, mask in masks.items())
        totals = {}
        for name, run in runs.items():
            # Match agent_report's within-session reduction order exactly.
            cap, full = sum((run.calls[k].bits[mask].sum(axis=0) for k, mask in masks.items()), np.zeros(2))
            totals[name] = float(cap), float(full)
        results[repo] = Repository(count, size, totals)
    if (
        len(reference.calls),
        len(results),
        sum(r.calls for r in results.values()),
        sum(r.bytes for r in results.values()),
    ) != COHORT:
        raise ValueError("Incomplete matched call cohort")
    return results


def _metrics(draws: np.ndarray) -> Metrics:
    cap, full = draws.T
    return Metrics(_estimate(cap), _estimate(full), _estimate(cap - full))


def _report(arms: dict[str, Sessions], start: int) -> Report:
    totals, draws = paired_repositories(list(arms.values()), start)
    scores = dict(zip(arms, draws.swapaxes(0, 1), strict=True))
    levels = {name: _metrics(x) for name, x in scores.items()}
    deltas = {f"{b}_minus_{a}": _metrics(scores[b] - scores[a]) for a, b in combinations(arms, 2)}
    return Report(**totals, sessions=len(arms["parent"]), levels=levels, deltas=deltas)


def _equal_repo(summary: Report, repositories: dict[int, Repository]) -> Report:
    # One unit of mass per repository yields its unweighted mean BPB under
    # the same repository draws as the byte-pooled estimate.
    units = {
        arm: {str(r): Calls(r, (0,), (1,), np.array([row.bits[arm]]) / row.bytes) for r, row in repositories.items()}
        for arm in summary.levels
    }
    equal = _report(units, 0)
    return replace(summary, levels=equal.levels, deltas=equal.deltas)


def _drift(current: Scores, prior: Scores) -> dict[str, Drift]:
    if current.checkpoint != prior.checkpoint or current.lengths != prior.lengths:
        raise ValueError("Prior cap uses a different checkpoint or tokenization")
    for uid, row in current.calls.items():
        old = prior.calls[uid]
        if (row.repo, row.history, row.sizes) != (old.repo, old.history, old.sizes):
            raise ValueError("Changed calls or histories vs prior panel")
    changes = np.concatenate([r.bits[:, 0] - prior.calls[k].bits[:, 0] for k, r in current.calls.items()])
    sizes = np.concatenate([r.sizes for r in current.calls.values()])
    history = np.concatenate([r.history for r in current.calls.values()])
    result = {}
    for label, start in (("eligible", MIN_HISTORY), ("all_selected_sessions", 0)):
        keep = history >= start
        n_bytes = int(sizes[keep].sum())
        diff = changes[keep]
        result[label] = Drift(
            len(diff),
            n_bytes,
            int(np.count_nonzero(diff)),
            float(diff.sum() / n_bytes),
            float(abs(diff).sum() / n_bytes),
            float(abs(diff).max()),
        )
    return result


def fit(
    paths: list[Path],
    *,
    qwen: Path | None = None,
    prior_parent: Path | None = None,
    prior_qwen: Path | None = None,
) -> Result:
    """Compare any subset of a branch's means with its 65K parent and optional Qwen."""
    if not paths or (prior_qwen and not qwen):
        raise ValueError("Provide the parent first and --qwen with --prior-qwen")
    manifests = {}
    parent = read(paths[0], manifests)
    if parent.name != "parent":
        raise ValueError("First score must be the raw 65K parent")
    runs = {}
    if qwen:
        reference = read(qwen, manifests)
        if reference.name != "qwen":
            raise ValueError("Expected pinned Qwen3.5-2B-Base")
        runs["qwen"] = reference
    runs["parent"] = parent
    for path in paths[1:]:
        trial = read(path, manifests)
        if trial.branch != parent.branch or trial.name in runs:
            raise ValueError("Expected distinct means on the same branch as the parent")
        runs[trial.name] = trial
    repos = paired_totals(runs)
    arms = {k: run.calls for k, run in runs.items()}
    primary = _report(arms, MIN_HISTORY)
    largest = max(repos, key=lambda r: repos[r].bytes)
    leave_out = {k: {uid: c for uid, c in rows.items() if c.repo != largest} for k, rows in arms.items()}
    # Drop sessions with no eligible calls before sampling deeper histories.
    deep = {k: {uid: c for uid, c in rows.items() if max(c.history) >= DEEP} for k, rows in arms.items()}
    drift = {
        arm: _drift(runs[arm], read(path, manifests, prior=True))
        for arm, path in (("parent", prior_parent), ("qwen", prior_qwen))
        if path is not None
    }
    return Result(
        parent.branch,
        PANEL_DIGEST,
        {k: run.checkpoint for k, run in runs.items()},
        primary,
        _equal_repo(primary, repos),
        _report(leave_out, MIN_HISTORY),
        largest,
        _report(deep, DEEP) if deep["parent"] else None,
        repos,
        drift,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Raw 65K parent followed by zero or more rolling means")
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--prior-parent", type=Path)
    parser.add_argument("--prior-qwen", type=Path)
    result = fit(**vars(parser.parse_args()))
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
