# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Transfer 262K recipe effects at comparable fractions of each width's budget.

    uv run python -m logbooks.169-mochiko-context.progress_transfer \
        --recipient d1536 --panel cross --exclude-overlap

Forecast paired changes versus ordinary on cross using complete smaller
widths. Primary averages widths. Nearest uses the largest donor, zero keeps
ordinary, and log_width fits a line in log width with at least two donors.
--raw repeats the procedure using final checkpoints instead of weight means.

Choose the smallest equal-domain full BPB among arms meeting all constraints
in each domain. Allow .0005 higher 4K, 16K and 64K BPB, no full loss increase
and no G64 loss. The best challenger minimizes the largest positive violation,
then mean full BPB. Ties follow arm order, ordinary first. Direction requires
strict full and G64 improvements. Strong also requires .0005 lower full BPB.

Only --verify ARM [ARM ...] opens recipient scores, adding ordinary automatically.
--panel fresh tests the same cross choices on independent recipient documents.
Resample documents jointly within a panel and separately across panels. Pool
bytes within source. Selection fractions repeat the decision on each draw.
Report regret only on complete grids and for feasible arms. The signed full
gap compares each fixed arm with each draw's best feasible loss. Errors
subtract observations. Negative primary_minus_method favors primary.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _check_match, _draws, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_262 import PILOTS as DIRECT_PILOTS
from .direct_transfer import Panel
from .horizon_262 import METRICS, _summary
from .long_books import HISTORY_GRID
from .mean_horizon import Metrics, _domains, _joint
from .mean_transfer import _mean_id
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .progress_recipes import PILOTS, WINDOWS
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .stop_262 import SIGNS
from .switch_transfer import Error, _errors
from .train import DIRECT_65K

ARMS = ("ordinary", "odds8", "odds32", "global15", "global20")
LIMITS = np.array([TOLERANCE, TOLERANCE, TOLERANCE, 0.0, 0.0])
type Effects = dict[str, np.ndarray]


@dataclass(frozen=True)
class Effect:
    delta: dict[str, Metrics]
    feasible: dict[str, Joint]
    direction: dict[str, Joint]
    strong: dict[str, Joint]


@dataclass(frozen=True)
class Forecast:
    selected: str
    selection_fraction: dict[str, float]
    challenger: str
    challenger_fraction: dict[str, float]
    effects: dict[str, Effect]


@dataclass(frozen=True)
class Regret:
    regret: float | None
    signed_full_gap: Estimate


@dataclass(frozen=True)
class Result:
    recipient: str
    panel: str
    raw: bool
    windows: dict[str, tuple[int, ...]]
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    exclude_overlap: str | None
    forecasts: dict[str, Forecast]
    actual: dict[str, Effect]
    errors: dict[str, dict[str, dict[str, Error]]]
    optimal: str | None
    regrets: dict[str, Regret]


def _levels(data: Scores, seed: int) -> np.ndarray:
    # Keep the reduction order fixed across partial and complete verification.
    views = []
    for cap in METRICS[:3]:
        rows = [v for k, v in sorted(data.items()) if k[2] == cap]
        views.append(_draws(rows, [data], RESAMPLES, seed)["micro"])
    levels = np.column_stack([x[:, 0] for x in views] + [views[0][:, 1]])
    return np.column_stack((levels, levels[:, 2] - levels[:, 3]))


def _read(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    arms: tuple[str, ...],
    reference: dict[str, Scores],
    raw: bool,
    exclude_overlap: str | None,
) -> tuple[dict[str, str], Effects]:
    steps = WINDOWS[size]
    identities, levels = {}, {}
    for arm in arms:
        original = (size, arm) == ("d2048", "ordinary")
        pilot = DIRECT_PILOTS[size] if original else PILOTS[size, arm]
        paths = [_checkpoint(f"grug/{pilot}", DIRECT_65K[size][1] + t) for t in steps]
        label = "dir" if original else "progress" + arm
        suffix = "" if raw else "mean"
        draws = {}
        for tag, panel in panels.items():
            source = PANELS[tag][0]
            path = root / f"cg169-{tag}-{size}-262x16{label}{suffix}-u{steps[-1]}-a.jsonl"
            identity = paths[-1] if raw else _mean_id(path, paths)
            if identities.setdefault(arm, identity) != identity:
                raise ValueError(f"Different checkpoint manifests across sources for {arm}")
            data = _scores(path, panel, source, size, identity)
            if tag not in reference:
                _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                reference[tag] = data
            else:
                _check_match(reference[tag], data)
                if any(row.n_tokens != reference[tag][k].n_tokens for k, row in data.items()):
                    raise ValueError(f"Changed target token counts in {path}")
            if tag == "project262" and exclude_overlap is not None:
                skip = overlapping_uid(panel.sha256, (r.uid for r in data.values()), exclude_overlap)
                data = {k: row for k, row in data.items() if row.uid != skip}
                if not data:
                    raise ValueError("Exclusion would leave an empty project panel")
            draws[source] = _levels(data, SEED + int(tag in GROUPS["fresh"]))
        levels[arm] = np.stack([draws["book"], draws["code"]])
    return identities, {arm: x - levels["ordinary"] for arm, x in levels.items()}


def _violation(x: np.ndarray) -> np.ndarray:
    return (x * SIGNS - LIMITS).max(axis=-1).clip(min=0)


def _effect(delta: np.ndarray) -> Effect:
    domains = _domains(delta)
    x = np.stack(list(domains.values()))
    feasible = _violation(x) == 0
    direction = feasible & (x[..., 3] < 0) & (x[..., 4] > 0)
    return Effect(
        {k: _summary(v) for k, v in domains.items()},
        _joint(feasible),
        _joint(direction),
        _joint(direction & (x[..., 3] <= -TOLERANCE)),
    )


def _select(effects: Effects) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Axes are arm and paired draw. The ordinary arm always has zero violation.
    cost = np.stack([_violation(effects[a]).max(axis=0) for a in ARMS])
    full = np.stack([effects[a][..., 3].mean(axis=0) for a in ARMS])
    feasible = np.where(cost == 0, full, np.inf)
    closest = cost[1:] == cost[1:].min(axis=0)
    challenger = np.where(closest, full[1:], np.inf).argmin(axis=0) + 1
    return feasible.argmin(axis=0), challenger, feasible.min(axis=0)


def _forecast(effects: Effects) -> Forecast:
    winner, challenger, _ = _select(effects)
    return Forecast(
        ARMS[winner[0]],
        {a: float(np.mean(winner[1:] == i)) for i, a in enumerate(ARMS)},
        ARMS[challenger[0]],
        {a: float(np.mean(challenger[1:] == i)) for i, a in enumerate(ARMS) if i},
        {a: _effect(x) for a, x in effects.items()},
    )


def _predict(donors: dict[str, Effects], recipient: str) -> dict[str, Effects]:
    if not donors:
        return {}
    widths = sorted(donors, key=lambda d: int(d[1:]))
    samples = {a: np.stack([donors[d][a] for d in widths]) for a in ARMS}
    methods = {
        "primary": {a: x.mean(axis=0) for a, x in samples.items()},
        "nearest": donors[widths[-1]],
        "zero": {a: np.zeros_like(x[0]) for a, x in samples.items()},
    }
    if len(widths) > 1:
        x = np.log([int(d[1:]) for d in (*widths, recipient)])
        dx = x[:-1] - x[:-1].mean()
        weights = 1 / len(widths) + dx * (x[-1] - x[:-1].mean()) / (dx @ dx)
        methods["log_width"] = {a: np.tensordot(weights, y, axes=1) for a, y in samples.items()}
    return methods


def fit(
    root: Path,
    cross: dict[str, Panel],
    recipient: str,
    verify: tuple[str, ...] = (),
    *,
    fresh: dict[str, Panel] | None = None,
    raw: bool = False,
    exclude_overlap: str | None = None,
) -> Result:
    """Choose on cross donor widths before loading the specified recipient comparisons."""
    if recipient not in WINDOWS or cross.keys() != set(GROUPS["cross"]):
        raise ValueError("Select a registered recipient and both cross domains")
    if fresh is not None and fresh.keys() != set(GROUPS["fresh"]):
        raise ValueError("Select both fresh domains")
    if not set(verify) <= set(ARMS) or len(set(verify)) != len(verify):
        raise ValueError("Verify only distinct registered arms")
    widths = [size for size in WINDOWS if int(size[1:]) < int(recipient[1:])]
    if not widths and not verify:
        raise ValueError("D768 needs --verify because it has no donor")
    reference, checkpoints, donors = {}, {}, {}
    for size in widths:
        checkpoints[size], donors[size] = _read(root, cross, size, ARMS, reference, raw, exclude_overlap)
    predictions = _predict(donors, recipient)
    forecasts = {method: _forecast(values) for method, values in predictions.items()}

    observed: Effects = {}
    if verify:
        arms = ("ordinary", *(a for a in ARMS[1:] if a in verify))
        checkpoints[recipient], observed = _read(root, fresh or cross, recipient, arms, reference, raw, exclude_overlap)
    actual = {arm: _effect(delta) for arm, delta in observed.items()}
    errors = {
        a: _errors({k: v[a] for k, v in predictions.items()}, y, "primary")
        for a, y in observed.items()
        if a != "ordinary" and predictions
    }
    optimal, regrets = None, {}
    if len(observed) == len(ARMS):
        best, _, loss = _select(observed)
        optimal = ARMS[best[0]]
        for arm, delta in observed.items():
            gap = _estimate(delta[..., 3].mean(axis=0) - loss)
            regret = gap.value if actual[arm].feasible["both_sources"].passed else None
            regrets[arm] = Regret(regret, gap)
    documents = {tag: sum(v.condition == "full" for v in rows.values()) for tag, rows in reference.items()}
    if "project262" in documents and exclude_overlap is not None:
        documents["project262"] -= 1
    return Result(
        recipient,
        "fresh" if fresh is not None else "cross",
        raw,
        {size: WINDOWS[size] for size in (*widths, recipient)},
        checkpoints,
        {tag: next(iter(data.values())).dataset_hash for tag, data in reference.items()},
        documents,
        exclude_overlap,
        forecasts,
        actual,
        errors,
        optimal,
        regrets,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, default="cross")
    parser.add_argument("--recipient", choices=WINDOWS, required=True)
    parser.add_argument("--verify", nargs="+", choices=ARMS, default=())
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    result = fit(
        args.root,
        panel_paths(args.corpus_dir, "cross"),
        args.recipient,
        tuple(args.verify),
        fresh=panel_paths(args.corpus_dir, "fresh") if args.panel == "fresh" else None,
        raw=args.raw,
        exclude_overlap=args.exclude_overlap,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
