# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Two frozen 65K transfers on book and code context gain (4K minus full BPB).

    uv run python -m logbooks.169-mochiko-context.paired_transfer \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz

Default forecasts use only d2048 4 and 16g up to 512. To score them, add
--verify-corners 512 or --verify-late 2048 and --resume CHILD PARENT for
each new continuation. Verification is cumulative through the given update.
To verify growing 16x alone from the 512 origin, append

    --verify-late 2048 --verify-late-arm 16g --resume \
        cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148 \
        cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb

This reads no 4x results after 512. The verified_level_16g_2048 table
reports paired absolute errors on that endpoint. The verified_level table
averages 1024 and 2048. Late contrasts require both measured arms.

Corners use the measured same-attention reference at the target budget.
Transfer the donor's 16 minus 4 effect to 4, or 4g minus 16g to 16g.
Compare with zero change from 4 or the same-attention reference, direct
transfer relative to 4, and the donor's mean exposure effect over attention.
Backtest d768 to d1024 at 128 and 256, and d1024 to d1536 at 128 for 16.
Report 4g alone as the two direct and same-attention rules coincide for 16.

Late forecasts add the completed smaller run's average gain per doubling
after 128, scaled by log2(target/origin). Donors can run past the target.
Require at least one donor doubling. This excludes the short d512 runs.
Backtest d768 to d1024 and d1024 to d2048 from 128, then with a rolling
origin. Compare with holding, inverse root, log, and their mean. Matched
horizons also allow direct donor increments and their mean with inverse
root. A contrast is an arm minus 4. Its forecast error also equals the
candidate level error after substituting the measured target control.

On the 4 and 16g pair, shared_slope adds the mean of the two donor rates
to each arm per doubling. This preserves their latest measured contrast.
The pair tables compare that challenger with separate rates on identical
trials. The original slope remains primary for the prospective forecasts.

Pool bytes within each domain and average domains before absolute error.
Average trials equally within width and widths equally. Paired intervals
resample documents across all runs, conditional on training trajectories.
Negative primary-minus-baseline MAE differences favor the transfer rule.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, attention_settings, matched_draws
from .budget_scorecard import ARMS, EARLY, PARENTS, PILOTS
from .dose import extrapolate
from .horizon import _chain, _checkpoint

PREFIX = (*EARLY, 128)
CORNERS = (128, 256, 512)
LATE = (1024, 2048)
TARGET = "d2048"
REFERENCES = ("4", "16g")
MISSING = ("16", "4g")
# Keep the cutoff fixed even as new files arrive.
DONORS = {"d768": (*PREFIX, 256, 384), "d1024": (*PREFIX, 256, 512, 1024)}
type Key = tuple[str, str, int]
type Gains = dict[Key, np.ndarray]


@dataclass(frozen=True)
class Trial:
    size: str
    arm: str
    update: int
    predictions: dict[str, np.ndarray]
    actual: np.ndarray | None


@dataclass(frozen=True)
class Forecast:
    domain: str
    quantity: str
    arm: str
    update: int
    predictions: dict[str, Estimate]
    primary: str
    actual: Estimate | None
    error: Estimate | None
    corner_minus_4: Estimate | None


@dataclass(frozen=True)
class Comparison:
    mae: Estimate
    primary_minus_method: Estimate


@dataclass(frozen=True)
class Benchmark:
    domain: str
    name: str
    trials: int
    primary: str
    methods: dict[str, Comparison]


def _inputs(
    root: Path, resume: dict[str, str], verify_corners: int, verify_late: int, verify_late_arm: str | None
) -> dict[Key, Path]:
    if any(child in PARENTS and PARENTS[child] != parent for child, parent in resume.items()):
        raise ValueError("Conflicting continuation parents")
    groups = [(size, ARMS, steps) for size, steps in DONORS.items()]
    late = tuple(t for t in LATE if t <= verify_late)
    groups.append(("d1536", ("4", "16"), PREFIX))
    for arm in REFERENCES:
        steps = late if verify_late_arm in (None, arm) else ()
        groups.append((TARGET, (arm,), (*PREFIX, 256, 512, *steps)))
    if verify_corners:
        groups.append((TARGET, MISSING, tuple(t for t in CORNERS if t <= verify_corners)))

    files = {}
    for size, arms, steps in groups:
        for arm in arms:
            paths = [root / f"cg169-p65-{size}-65x{arm}-u{t}-a.jsonl" for t in steps]
            if _checkpoint(paths[0]).name != PILOTS[size, arm]:
                raise ValueError(f"Unexpected primary trajectory for {size} {arm}")
            run = _chain(paths, list(steps), PARENTS | resume)
            settings = dict(stage="ctx65k")
            if arm.endswith("g"):
                settings.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
            if run.attention != attention_settings(settings):
                raise ValueError(f"Unexpected inference settings for {size} {arm}")
            files.update({(size, arm, t): p for t, p in zip(steps, paths, strict=True)})
    return files


def _corner(g: Gains, size: str, donor: str, arm: str, t: int) -> Trial:
    ref = "4" if arm == "16" else "16g"
    base = g[size, ref, t]
    pooled = (g[donor, "16", t] - g[donor, "4", t] + g[donor, "16g", t] - g[donor, "4g", t]) / 2
    predictions = {
        "exposure": base + (g[donor, arm, t] - g[donor, ref, t]),
        "zero_vs_4": g[size, "4", t],
        "zero_exposure": base,
        "direct_vs_4": g[size, "4", t] + (g[donor, arm, t] - g[donor, "4", t]),
        "pooled_exposure": base + (pooled if arm == "16" else -pooled),
    }
    return Trial(size, arm, t, predictions, g.get((size, arm, t)))


def _late(g: Gains, size: str, donor: str, arm: str, updates: tuple[int, ...], t: int) -> Trial:
    fit = extrapolate(list(updates), t, np.column_stack([g[size, arm, u] for u in updates]))
    start, end = updates[-1], DONORS[donor][-1]
    if end < 256:
        raise ValueError("Need a full donor doubling from 128")
    rate = (g[donor, arm, end] - g[donor, arm, 128]) / np.log2(end / 128)
    predictions = {
        "slope": fit["last"] + np.log2(t / start) * rate,
        "hold": fit["last"],
        "inverse_root": fit["power-0.5"],
        "log": fit["log"],
        "mean_root_log": (fit["power-0.5"] + fit["log"]) / 2,
    }
    if arm in REFERENCES:
        change = np.mean([g[donor, a, end] - g[donor, a, 128] for a in REFERENCES], axis=0)
        predictions["shared_slope"] = fit["last"] + np.log2(t / start) * change / np.log2(end / 128)
    if t in DONORS[donor]:
        predictions["increment"] = fit["last"] + (g[donor, arm, t] - g[donor, arm, start])
        predictions["blend"] = (predictions["increment"] + fit["power-0.5"]) / 2
    return Trial(size, arm, t, predictions, g.get((size, arm, t)))


def _contrasts(rows: list[Trial]) -> list[Trial]:
    controls = {(r.size, r.update): r for r in rows if r.arm == "4"}
    result = []
    for row in rows:
        if row.arm == "4":
            continue
        ref = controls[row.size, row.update]
        diff = {k: v - ref.predictions[k] for k, v in row.predictions.items()}
        diff["zero"] = np.zeros_like(diff["hold"])
        actual = None if row.actual is None or ref.actual is None else row.actual - ref.actual
        result.append(Trial(row.size, row.arm, row.update, diff, actual))
    return result


def _benchmark(domain: str, name: str, primary: str, rows: list[Trial]) -> Benchmark:
    counts = Counter(row.size for row in rows)
    weights = [1 / counts[row.size] for row in rows]
    # Some horizons exceed the completed donor. Compare increments on their own matched subset.
    common = set.intersection(*(set(row.predictions) for row in rows))
    errors = {}
    for key in sorted(common):
        values = []
        for row in rows:
            assert row.actual is not None
            values.append(abs(row.predictions[key] - row.actual))
        errors[key] = np.average(values, axis=0, weights=weights)
    methods = {k: Comparison(_estimate(v), _estimate(errors[primary] - v)) for k, v in errors.items()}
    return Benchmark(domain, name, len(rows), primary, methods)


def _evaluate(g: Gains, domain: str) -> tuple[list[Forecast], list[Benchmark]]:
    corners = [_corner(g, "d1024", "d768", arm, t) for arm in MISSING for t in (128, 256)]
    corners.append(_corner(g, "d1536", "d1024", "16", 128))
    tables = [_benchmark(domain, "corner", "exposure", corners)]
    tables.append(_benchmark(domain, "corner_4g", "exposure", [r for r in corners if r.arm == "4g"]))
    for mode in ("fixed", "rolling"):
        levels = []
        for size, donor, arms, targets in (
            ("d1024", "d768", ARMS, (256, 512, 1024)),
            (TARGET, "d1024", REFERENCES, (256, 512)),
        ):
            updates = PREFIX
            for t in targets:
                levels.extend(_late(g, size, donor, a, updates, t) for a in arms)
                if mode == "rolling":
                    updates = (*updates, t)
        for quantity, rows in (("level", levels), ("contrast", _contrasts(levels))):
            tables.append(_benchmark(domain, f"{mode}_{quantity}", "slope", rows))
            pair = [r for r in rows if r.arm in REFERENCES]
            tables.append(_benchmark(domain, f"{mode}_pair_{quantity}", "shared_slope", pair))
            if mode == "fixed":
                subset = [r for r in rows if "increment" in r.predictions]
                tables.append(_benchmark(domain, f"matched_{quantity}", "slope", subset))

    forecasts = []
    corners = [_corner(g, TARGET, "d1024", arm, t) for t in CORNERS for arm in MISSING]
    levels = [_late(g, TARGET, "d1024", a, (*PREFIX, 256, 512), t) for t in LATE for a in REFERENCES]
    for quantity, primary, rows in (
        ("corner", "exposure", corners),
        ("level", "slope", levels),
        ("contrast", "slope", _contrasts(levels)),
    ):
        known = [r for r in rows if r.actual is not None]
        if known:
            tables.append(_benchmark(domain, f"verified_{quantity}", primary, known))
            if quantity == "corner":
                tables.append(_benchmark(domain, "verified_corner_4g", primary, [r for r in known if r.arm == "4g"]))
            if quantity == "level" and len({r.arm for r in known}) == 1:
                for row in known:
                    tables.append(_benchmark(domain, f"verified_level_{row.arm}_{row.update}", primary, [row]))
        for row in rows:
            estimate = row.predictions[primary]
            forecasts.append(
                Forecast(
                    domain,
                    quantity,
                    row.arm,
                    row.update,
                    {k: _estimate(v) for k, v in row.predictions.items()},
                    primary,
                    _estimate(row.actual) if row.actual is not None else None,
                    _estimate(estimate - row.actual) if row.actual is not None else None,
                    _estimate(estimate - g[TARGET, "4", row.update]) if quantity == "corner" else None,
                )
            )
    return forecasts, tables


def scorecard(
    root: Path,
    corpus: Path,
    *,
    resume: dict[str, str] | None = None,
    verify_corners: int = 0,
    verify_late: int = 0,
    verify_late_arm: str | None = None,
) -> tuple[list[Forecast], list[Benchmark]]:
    """Forecast d2048 and evaluate frozen comparisons with shared document resamples."""
    if verify_corners not in (0, *CORNERS) or verify_late not in (0, *LATE):
        raise ValueError("Unknown verification budget")
    if verify_late_arm is not None and (not verify_late or verify_late_arm not in REFERENCES):
        raise ValueError("Single-arm verification requires a late budget and one of 4 or 16g")
    files = _inputs(root, resume or {}, verify_corners, verify_late, verify_late_arm)
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    samples["book_code"] = (samples["book"] + samples["code"]) / 2
    forecasts, tables = [], []
    for domain, data in samples.items():
        gains = dict(zip(files, (data[..., 0] - data[..., 1]).T, strict=True))
        predictions, benchmarks = _evaluate(gains, domain)
        forecasts.extend(predictions)
        tables.extend(benchmarks)
    return forecasts, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--resume", nargs=2, action="append", default=[], metavar=("CHILD", "PARENT"))
    parser.add_argument("--verify-corners", type=int, choices=CORNERS, default=0)
    parser.add_argument("--verify-late", type=int, choices=LATE, default=0)
    parser.add_argument("--verify-late-arm", choices=REFERENCES, help="Limit late verification to one reference arm")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if len(dict(args.resume)) != len(args.resume):
        parser.error("Duplicate continuation ID")
    forecasts, tables = scorecard(
        args.root,
        args.corpus,
        resume=dict(args.resume),
        verify_corners=args.verify_corners,
        verify_late=args.verify_late,
        verify_late_arm=args.verify_late_arm,
    )
    if args.json:
        payload = dict(forecasts=list(map(asdict, forecasts)), benchmarks=list(map(asdict, tables)))
        print(json.dumps(payload, allow_nan=False))
        return
    print("d2048 book/code     arm   update   forecast    vs 4      actual      error       shared")
    for row in forecasts:
        if row.domain == "book_code":
            diff = "-" if row.corner_minus_4 is None else f"{row.corner_minus_4.value:+.8f}"
            actual = "-" if row.actual is None else f"{row.actual.value:.8f}"
            error = "-" if row.error is None else f"{row.error.value:+.8f}"
            point = row.predictions[row.primary].value
            shared = row.predictions.get("shared_slope")
            challenger = "-" if shared is None else f"{shared.value:.8f}"
            print(
                f"{row.quantity:18} {row.arm:4} {row.update:5}  {point:.8f} "
                f"{diff:>11} {actual:>10} {error:>11} {challenger:>11}"
            )
    print("Book/code benchmark, N, method, MAE, primary minus method [95%]. Use --json for separate domains.")
    for table in tables:
        if table.domain == "book_code":
            for key, result in table.methods.items():
                d = result.primary_minus_method
                ci = f"{d.value:+.8f} [{d.low:+.8f}, {d.high:+.8f}]"
                print(f"{table.name:22} {table.trials:2} {key:16} {result.mae.value:.8f}  {ci}")


if __name__ == "__main__":
    main()
