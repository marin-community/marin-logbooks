# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast direct 262K training on 96 books and 63 projects.

    uv run python -m logbooks.169-mochiko-context.horizon_262 --recipient d2048 --origin 0

Only --verify U [U ...] opens later recipient observations. At origin zero,
the 65K parent is the anchor. D2048 targets from 64 on at this origin are
primary. Later origins use exactly three recipient saves ending at the origin.

Fraction and rate add mean smaller-width changes at equal fractions of the
262K budget and equal cumulative absolute scheduled MuonH LR respectively.
Nearest uses the largest supporting width under fraction. Blend averages
fraction and a local inverse-square-root fit with equal weights. Donor pairs
are in updates. Interpolate in log clock time only between positive saves.
Zero maps to the parent exactly. Omit unsupported donors and methods.

Pool bytes within each source, then average sources equally. Errors subtract
observations. Intervals resample paired documents conditional on these runs.
For a sensitivity check, --exclude-overlap HEX removes one project after
validation by SHA-256 of the concatenated dataset hash and document UID.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_262K, lce_continuation
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import ladder_schedule

from .analysis import Estimate, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .corpus import TOKENIZER_REVISION
from .direct_262 import BUDGETS, DIRECT_END, LONG_TARGETS, PILOTS, SAVES, Curve, _at
from .direct_transfer import Panel
from .dose import extrapolate
from .long_books import HISTORY_GRID
from .matched_exposure import INHERITED
from .pool_audit import overlapping_uid
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .train import DIRECT_65K, _extension_layout

GRID = {**SAVES, "d2048": SAVES["d2048"] + LONG_TARGETS}
# A three-save fit needs consecutive doublings and a later target.
ORIGINS = {
    size: (0, *(t for t in saves[:-1] if t // 2 in saves and t // 4 in saves))
    for size, saves in GRID.items()
    if size != "d768"
}
METRICS = ("4k", "16k", "64k", "full", "G64")
type Span = tuple[float, float]
type Draws = tuple[int, np.ndarray, dict[str, np.ndarray], dict[str, dict[str, Span]], Span, np.ndarray | None]


@dataclass(frozen=True)
class Projection:
    recipient: str
    origin: int
    target: int
    exclude_overlap: str | None
    primary: bool
    method: str
    donors: dict[str, Span]
    cumulative_lr: Span
    forecast: dict[str, Estimate]
    actual: dict[str, Estimate] | None
    error: dict[str, Estimate] | None
    max_error: Estimate | None
    g64_absolute_error: Estimate | None
    minus_hold: Estimate | None
    g64_minus_hold: Estimate | None


@cache
def _rates(size: str) -> dict[int, float]:
    # Optax first consumes the parent's restored count. Skipped training in
    # the two earlier phases never advances the schedule to its nominal origin.
    schedule = ladder_schedule(_extension_layout(size, LCE_262K, None).rung)
    extension = lce_continuation(schedule.steps, LCE_262K).schedule_extension
    optimizer = replace(schedule.optimizer, schedule_extension=extension)
    start = DIRECT_65K[size][1]
    with jax.default_device(jax.devices("cpu")[0]):
        counts = jnp.arange(start, start + BUDGETS[size])
        rates = np.asarray(jax.vmap(optimizer.lr_scheduler(schedule.steps))(counts), dtype=np.float64)
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise ValueError("Expected positive finite scheduled MuonH rates")
    cumulative = np.cumsum(rates)
    return {0: 0.0, **{t: float(cumulative[t - 1]) for t in GRID[size]}}


def _rate_step(size: str, at: float) -> float | None:
    if at == 0:
        return 0.0
    steps = GRID[size]
    clock = _rates(size)
    if not clock[steps[0]] <= at <= clock[steps[-1]]:
        return None
    # Convert to a fractional donor update so _at's log-update interpolation
    # has exactly the weights of linear interpolation in log cumulative LR.
    hi = next(t for t in steps if clock[t] >= at)
    if clock[hi] == at:
        return float(hi)
    lo = steps[steps.index(hi) - 1]
    fraction = np.log(at / clock[lo]) / np.log(clock[hi] / clock[lo])
    return float(lo * (hi / lo) ** fraction)


def _read(
    root: Path,
    tag: str,
    panel: Panel,
    keys: list[tuple[str, int]],
    held: list[tuple[str, int]],
    *,
    exclude_overlap: str | None = None,
) -> np.ndarray:
    source = PANELS[tag][0]
    files = []
    for size, step in keys + held:
        run, start = DIRECT_65K[size]
        label = "65dir"
        if step:
            pilot = DIRECT_END if size == "d2048" and step > 128 else PILOTS[size]
            run, label = f"grug/{pilot}", f"262x16dir-u{step}"
        path = root / f"cg169-{tag}-{size}-{label}-a.jsonl"
        expected = source, size, _checkpoint(run, start + step), panel.sha256, INHERITED
        with path.open() as stream:
            for row in map(json.loads, stream):
                identity = row["source"], row["size"], row["checkpoint"], row["dataset_hash"], attention_settings(row)
                if identity != expected or any(
                    row.get(k) is not None for k in ("global_kv", "tail_slope", "query_gate_scale", "recent_beta")
                ):
                    raise ValueError(f"Unexpected checkpoint, corpus or attention in {path}")
                if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                    raise ValueError(f"Changed tokenizer in {path}")
        scores = read_scores(path)
        if files:
            _check_match(files[0], scores)
            if any(row.n_tokens != files[0][key].n_tokens for key, row in scores.items()):
                raise ValueError(f"Changed target token counts in {path}")
        else:
            _check_corpus(panel.corpus, scores, HISTORY_GRID, [source], 0)
        files.append(scores)

    if exclude_overlap is not None and tag == "project262":
        uids = [s.uid for s in files[0].values() if s.condition == "full"]
        skip = overlapping_uid(panel.sha256, uids, exclude_overlap)
        if len(uids) == 1:
            raise ValueError("Exclusion would leave an empty project panel")
        files = [{k: s for k, s in scores.items() if s.uid != skip} for scores in files]

    # Separate matrices make the forecasts bitwise independent of verification.
    batches = []
    for group in (files[: len(keys)], files[len(keys) :]):
        if group:
            views = _samples(files[0], [source], list(METRICS[:3]), group)[source]
            views["G64"] = views["64k"] - views["full"]
            batches.append(np.stack([views[m] for m in METRICS], axis=-1))
    return np.concatenate(batches, axis=1).swapaxes(0, 1)


def _summary(values: np.ndarray) -> dict[str, Estimate]:
    return {key: _estimate(v) for key, v in zip(METRICS, values.T, strict=True)}


def _predict(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    origin: int,
    verify: tuple[int, ...] = (),
    *,
    exclude_overlap: str | None = None,
) -> Iterator[Draws]:
    if not panels or not panels.keys() <= set(GROUPS["cross"]) or origin not in ORIGINS[recipient]:
        raise ValueError("Use cross panels and a registered origin")
    targets = [t for t in GRID[recipient] if t > origin]
    if not set(verify) <= set(targets) or len(set(verify)) != len(verify):
        raise ValueError("Verify only distinct later saves")
    prefix = (origin // 4, origin // 2, origin) if origin else (0,)
    donors = [d for d in GRID if BUDGETS[d] < BUDGETS[recipient]]
    keys = [(recipient, t) for t in prefix]
    keys += [(d, t) for d in donors for t in (GRID[d] if origin else (0, *GRID[d]))]
    held = [(recipient, t) for t in verify]
    paired = np.mean(
        [_read(root, tag, panel, keys, held, exclude_overlap=exclude_overlap) for tag, panel in panels.items()], axis=0
    )
    curves: dict[str, Curve] = {d: {} for d in donors}
    values = dict(zip(keys + held, paired, strict=True))
    for d, t in keys:
        if d in curves:
            curves[d][t] = values[d, t]
    hold = values[recipient, origin]
    clock = _rates(recipient)
    for target in targets:
        span = clock[origin], clock[target]
        forecast = {"hold": hold}
        support: dict[str, dict[str, Span]] = {"fraction": {}, "rate": {}}
        for d in donors:
            a, b = (u * BUDGETS[d] / BUDGETS[recipient] for u in (origin, target))
            if (not origin or a >= GRID[d][0]) and GRID[d][0] <= b <= GRID[d][-1]:
                support["fraction"][d] = a, b
            first, last = (_rate_step(d, x) for x in span)
            if first is not None and last is not None:
                support["rate"][d] = first, last
        if widths := support["fraction"]:
            nearest = next(reversed(widths))
            support["nearest"] = {nearest: widths[nearest]}
        for method, widths in support.items():
            if widths:
                changes = [_at(curves[d], b) - _at(curves[d], a) for d, (a, b) in widths.items()]
                forecast[method] = hold + np.mean(changes, axis=0)
        if origin:
            y = np.stack([values[recipient, t] for t in prefix], axis=-1)
            fit_local = extrapolate(list(prefix), target, y.reshape(-1, len(prefix)))
            forecast["inverse_root"] = fit_local["power-0.5"].reshape(hold.shape)
            if "fraction" in forecast:
                forecast["blend"] = (forecast["inverse_root"] + forecast["fraction"]) / 2
                support["blend"] = support["fraction"]

        yield target, hold, forecast, support, span, values.get((recipient, target))


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    origin: int,
    verify: tuple[int, ...] = (),
    *,
    exclude_overlap: str | None = None,
) -> Iterator[Projection]:
    """Forecast every later save using only the registered prefix and strictly smaller donors."""
    if panels.keys() != set(GROUPS["cross"]):
        raise ValueError("Use both cross panels")
    draws = _predict(root, panels, recipient, origin, verify, exclude_overlap=exclude_overlap)
    for target, hold, forecast, support, span, actual in draws:
        for method, prediction in forecast.items():
            error = worst = gain = delta = delta_gain = None
            if actual is not None:
                error = prediction - actual
                worst = abs(error).max(axis=1)
                gain = abs(error[:, -1])
                delta = worst - abs(hold - actual).max(axis=1)
                delta_gain = gain - abs(hold[:, -1] - actual[:, -1])
            yield Projection(
                recipient,
                origin,
                target,
                exclude_overlap,
                recipient == "d2048" and origin == 0 and target >= 64,
                method,
                support.get(method, {}),
                span,
                _summary(prediction),
                _summary(actual) if actual is not None else None,
                _summary(error) if error is not None else None,
                _estimate(worst) if worst is not None else None,
                _estimate(gain) if gain is not None else None,
                _estimate(delta) if delta is not None else None,
                _estimate(delta_gain) if delta_gain is not None else None,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=ORIGINS, required=True)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--verify", type=int, nargs="+", default=())
    parser.add_argument("--exclude-overlap", type=str.lower, metavar="HEX")
    args = parser.parse_args()
    panels = panel_paths(args.corpus_dir, "cross")
    for row in fit(
        args.root, panels, args.recipient, args.origin, tuple(args.verify), exclude_overlap=args.exclude_overlap
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
