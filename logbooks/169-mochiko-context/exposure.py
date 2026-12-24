# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast 65K or 262K extension gain and component losses from two anchors.

    uv run python -m logbooks.169-mochiko-context.exposure \
        --corpus PANEL --series U8 U32 U64 U128 U256 U384 \
        --updates 8 32 64 128 256 384 --target 1024

Add --verify U1024 to score the frozen forecasts. Include the original pilot
and pass --resume CHILD_ID PARENT_ID for each continuation. The last update b
and the preceding save nearest b/4 in log space (earliest on ties) determine
the line in inverse square root of cumulative learning rate. Sum the Grug
rates from the phase handoff in units of the unscaled ladder peak.

Compare rate with steps (the same anchors in raw update time), hold, and
inverse_root (least squares on all prefix saves when at least three exist).
At 65K use 4K vs full on the equal-weight book/code mean. At 262K use 64K
vs full on books. Pool bytes per domain. Errors are predicted minus observed.
Negative rate-minus-method differences favor rate. Paired 95% intervals
resample documents across checkpoints, conditional on the training runs.
"""

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K, lce_continuation
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import ladder_schedule

from .analysis import Estimate, _estimate, matched_draws
from .dose import extrapolate
from .horizon import Checkpoint, _chain
from .train import _extension_layout

# Restrict to the planned trajectories with one shared learning-rate schedule.
VARIANT = re.compile(
    r"(?:-direct4k|-direct65|-p\d+|-s\d+)?(?:-growing|-early|-inherit|-anchored)?"
    r"(?:-n\d+cp\d+)?(?:-lr(\d+(?:p\d+)?))?(?:-gb200)?"
)


@dataclass(frozen=True)
class Forecast:
    size: str
    stage: str
    series: str
    condition: str
    domain: str
    metric: str
    handoff: int
    anchors: tuple[int, int]
    exposure: dict[int, float]
    observed: dict[int, float]
    target: int
    forecast: dict[str, Estimate]
    forecast_change: dict[str, Estimate]
    actual: Estimate | None
    actual_change: Estimate | None
    error: dict[str, Estimate] | None
    rate_absolute_error_minus_method: dict[str, Estimate] | None


def _clock(run: Checkpoint, handoff: int, steps: list[int]) -> dict[int, float]:
    variant = VARIANT.fullmatch(run.recipe[1])
    if not variant or run.stage not in ("ctx65k", "ctx262k"):
        raise ValueError("Expected a 65K or 262K pilot with a single learning-rate schedule")
    phase = LCE_65K if run.stage == "ctx65k" else LCE_262K
    schedule = ladder_schedule(_extension_layout(run.size, phase, None).rung)
    continuation = lce_continuation(schedule.steps, phase)
    # A shortened 65K parent retains its actual optimizer count but grants
    # only the published 262K duration, just as in train.pilot.
    budget = continuation.stop_step - (continuation.start_step if phase == LCE_262K else handoff)
    if handoff < schedule.steps or max(steps[-1], run.end) > budget:
        raise ValueError("Checkpoint or forecast outside the phase budget")
    scale = float((variant[1] or "1").replace("p", "."))
    peak = schedule.optimizer.learning_rate
    optimizer = replace(
        schedule.optimizer, schedule_extension=continuation.schedule_extension, learning_rate=peak * scale
    )
    with jax.default_device(jax.devices("cpu")[0]):
        counts = jnp.arange(handoff, handoff + steps[-1])
        rates = np.asarray(jax.vmap(optimizer.lr_scheduler(schedule.steps))(counts), dtype=np.float64)
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise ValueError("Expected positive finite learning rates")
    accumulated = np.cumsum(rates / peak)
    return {u: float(accumulated[u - 1]) for u in steps}


def _weight(a: float, b: float, target: float) -> float:
    return (1 - math.sqrt(b / target)) / (math.sqrt(b / a) - 1)


def fit(
    series: list[Path],
    corpus: Path,
    updates: list[int],
    target: int,
    *,
    verify: Path | None = None,
    parents: dict[str, str] | None = None,
) -> list[Forecast]:
    """Predict the three paired metrics using calibration observations only."""
    steps = [*updates, target]
    if len(series) != len(updates) or len(updates) < 2 or updates[0] <= 0 or min(np.diff(steps)) <= 0:
        raise ValueError("Provide at least two increasing positive budgets below target and one score per budget")
    paths = [*series, verify] if verify else series
    run = _chain(paths, steps if verify else updates, parents or {})
    with series[0].open() as stream:
        handoff = int(json.loads(next(stream))["checkpoint"].rsplit("/step-", 1)[1]) - updates[0]
    exposure = _clock(run, handoff, steps)
    b = updates[-1]
    i = min(range(len(updates) - 1), key=lambda j: abs(math.log2(updates[j] / b) + 2))
    a = updates[i]
    rate_weight = _weight(exposure[a], exposure[b], exposure[target])
    step_weight = _weight(a, b, target)
    sources, condition = (("book", "code"), "4k") if run.stage == "ctx65k" else (("book",), "64k")
    samples = matched_draws(paths, corpus, sources, condition)
    draws = np.mean([samples[source] for source in sources], axis=0)
    short, full = draws[..., 0], draws[..., 1]
    results = []
    for metric, data in (("short", short), ("full", full), ("gain", short - full)):
        prefix = data[:, : len(updates)]
        last = prefix[:, -1]
        delta = last - prefix[:, i]
        fits = {"hold": last, "steps": last + delta * step_weight, "rate": last + delta * rate_weight}
        if len(updates) >= 3:
            fits["inverse_root"] = extrapolate(updates, target, prefix)["power-0.5"]
        actual = change = errors = differences = None
        if verify:
            outcome = data[:, -1]
            actual, change = _estimate(outcome), _estimate(outcome - last)
            errors = {k: _estimate(v - outcome) for k, v in fits.items()}
            rate_error = abs(fits["rate"] - outcome)
            differences = {k: _estimate(rate_error - abs(v - outcome)) for k, v in fits.items() if k != "rate"}
        results.append(
            Forecast(
                size=run.size,
                stage=run.stage,
                series=series[-1].name,
                condition=condition,
                domain="_".join(sources),
                metric=metric,
                handoff=handoff,
                anchors=(a, b),
                exposure=exposure,
                observed=dict(zip(updates, prefix[0].tolist(), strict=True)),
                target=target,
                forecast={k: _estimate(v) for k, v in fits.items()},
                forecast_change={k: _estimate(v - last) for k, v in fits.items()},
                actual=actual,
                actual_change=change,
                error=errors,
                rate_absolute_error_minus_method=differences,
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--series", type=Path, nargs="+", required=True)
    parser.add_argument("--updates", type=int, nargs="+", required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--resume", action="append", nargs=2, default=[], metavar=("CHILD_ID", "PARENT_ID"))
    args = parser.parse_args()
    parents = dict(args.resume)
    if len(parents) != len(args.resume):
        parser.error("Duplicate continuation ID")
    for row in fit(args.series, args.corpus, args.updates, args.target, verify=args.verify, parents=parents):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
