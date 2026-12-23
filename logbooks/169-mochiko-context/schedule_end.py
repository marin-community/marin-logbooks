# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the close of the d768 and d1024 65K schedules, frozen at cde60125.

    uv run python -m logbooks.169-mochiko-context.schedule_end \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz

Default inputs stop at 384 and 1024. Add --verify d768 to observe update
534 and transfer its change since 384 to d1024. Add --verify d1024 instead
to observe both endpoints. The extra d768 save at 512 stays outside the fit.

G is 4K minus full BPB, pooled by bytes per domain then averaged over books
and code. Anchored log continues the slope per doubling from 128 to the last
known point. Log and inverse root fit all calibration saves. Transfer adds
the raw d768 increment at the same recipe. Contrasts subtract 4x standard.
Forecast errors are predicted minus actual. MAEs weight widths equally and
arms equally within width. Negative paired MAE differences favor anchored log.
Intervals resample documents jointly across runs and condition on the pilots.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, attention_settings, matched_draws
from .budget_scorecard import ARMS, PARENTS, PILOTS
from .dose import extrapolate
from .horizon import _chain, _checkpoint
from .paired_transfer import DONORS, Benchmark, Key, Trial, _benchmark, _contrasts

ENDS = {"d768": 534, "d1024": 1429}
ENDPOINTS = {
    ("d768", "4"): "cg169-d768-65k-x4-534-from384-91165031",
    ("d768", "4g"): "cg169-d768-65k-x4-534-growing-from384-59d2cffa",
    ("d768", "16"): "cg169-d768-65k-x16-534-from384-6a03547f",
    ("d768", "16g"): "cg169-d768-65k-x16-534-growing-from384-4186e0ed",
    ("d1024", "4"): "cg169-d1024-65k-x4-1429-from1024-07280659",
    ("d1024", "4g"): "cg169-d1024-65k-x4-1429-growing-from1024-618e7204",
    ("d1024", "16"): "cg169-d1024-65k-x16-1429-from1024-9b5263c5",
    ("d1024", "16g"): "cg169-d1024-65k-x16-1429-growing-from1024-444c3823",
}
PRIMARY = "anchored_log"


@dataclass(frozen=True)
class Forecast:
    size: str
    arm: str
    update: int
    quantity: str
    predictions: dict[str, Estimate]
    actual: Estimate | None
    errors: dict[str, Estimate]


@dataclass(frozen=True)
class Change:
    size: str
    arm: str
    metric: str
    from_128_to_last: Estimate
    last_to_end: Estimate
    last_to_end_minus_projection: Estimate


@dataclass(frozen=True)
class Report:
    forecasts: list[Forecast]
    benchmarks: list[Benchmark]
    changes: list[Change]


def _inputs(root: Path, verify: str | None) -> dict[Key, Path]:
    files = {}
    for size, end in ENDS.items():
        calibration = DONORS[size]
        steps = list(calibration)
        if verify is not None and end <= ENDS[verify]:
            steps.append(end)
        for arm in ARMS:
            paths = [root / f"cg169-p65-{size}-65x{arm}-u{t}-a.jsonl" for t in steps]
            if _checkpoint(paths[0]).name != PILOTS[size, arm]:
                raise ValueError(f"Unexpected primary trajectory for {size} {arm}")
            parents = PARENTS | {ENDPOINTS[size, arm]: _checkpoint(paths[len(calibration) - 1]).name}
            run = _chain(paths, steps, parents)
            settings = dict(stage="ctx65k")
            if arm.endswith("g"):
                settings.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
            if run.attention != attention_settings(settings):
                raise ValueError(f"Unexpected inference settings for {size} {arm}")
            files.update({(size, arm, t): p for t, p in zip(steps, paths, strict=True)})
    return files


def scorecard(root: Path, corpus: Path, *, verify: str | None = None) -> Report:
    """Forecast all eight endpoints and verify only the requested widths."""
    files = _inputs(root, verify)
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    pooled = (samples["book"] + samples["code"]) / 2
    # Columns are short loss, full loss and context gain.
    metrics = np.dstack((pooled, pooled[..., 0] - pooled[..., 1]))
    data = dict(zip(files, metrics.transpose(1, 0, 2), strict=True))
    levels, changes = [], []
    for size, end in ENDS.items():
        updates = DONORS[size]
        last = updates[-1]
        scale = np.log2(end / last) / np.log2(last / 128)
        for arm in ARMS:
            gain = np.column_stack([data[size, arm, t][:, 2] for t in updates])
            fit = extrapolate(list(updates), end, gain)
            earlier = data[size, arm, last] - data[size, arm, 128]
            predictions = {
                PRIMARY: fit["last"] + earlier[:, 2] * scale,
                "hold": fit["last"],
                "log": fit["log"],
                "inverse_root": fit["power-0.5"],
            }
            if size == "d1024" and ("d768", arm, 534) in data:
                delta = data["d768", arm, 534] - data["d768", arm, 384]
                predictions["transfer"] = fit["last"] + delta[:, 2]
            actual = data.get((size, arm, end))
            levels.append(Trial(size, arm, end, predictions, None if actual is None else actual[:, 2]))
            if actual is not None:
                late = actual - data[size, arm, last]
                for i, metric in enumerate(("short", "full", "gain")):
                    changes.append(
                        Change(
                            size,
                            arm,
                            metric,
                            _estimate(earlier[:, i]),
                            _estimate(late[:, i]),
                            _estimate(late[:, i] - earlier[:, i] * scale),
                        )
                    )

    forecasts, tables = [], []
    for quantity, rows in (("level", levels), ("contrast", _contrasts(levels))):
        known = [row for row in rows if row.actual is not None]
        if known:
            tables.append(_benchmark("book_code", quantity, PRIMARY, known))
        if verify == "d1024":
            # Transfer only has a smaller donor for the second width.
            for size in ENDS:
                group = [r for r in known if r.size == size]
                tables.append(_benchmark("book_code", f"{size}_{quantity}", PRIMARY, group))
        for row in rows:
            predictions = {k: _estimate(v) for k, v in row.predictions.items()}
            actual = row.actual
            errors = {} if actual is None else {k: _estimate(v - actual) for k, v in row.predictions.items()}
            forecasts.append(
                Forecast(
                    row.size,
                    row.arm,
                    row.update,
                    quantity,
                    predictions,
                    _estimate(actual) if actual is not None else None,
                    errors,
                )
            )
    return Report(forecasts, tables, changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--verify", choices=ENDS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = scorecard(args.root, args.corpus, verify=args.verify)
    if args.json:
        print(json.dumps(asdict(report), allow_nan=False))
        return
    methods = (PRIMARY, "hold", "inverse_root", "log", "transfer")
    print("Width  Arm  Quantity     anchored     hold        root         log       transfer    actual")
    for row in report.forecasts:
        points = [row.predictions.get(k) for k in methods] + [row.actual]
        values = " ".join(f"{p.value:11.8f}" if p else f"{'-':>11}" for p in points)
        print(f"{row.size:6} {row.arm:4} {row.quantity:9} {values}")
    for table in report.benchmarks:
        for method, result in table.methods.items():
            d = result.primary_minus_method
            ci = f"{d.value:+.8f} [{d.low:+.8f}, {d.high:+.8f}]"
            print(f"{table.name:16} {method:14} MAE {result.mae.value:.8f}  anchored minus method {ci}")


if __name__ == "__main__":
    main()
