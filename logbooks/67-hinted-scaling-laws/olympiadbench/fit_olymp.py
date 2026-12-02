"""Fit hinted scaling laws to the Mix25 hinted OlympiadBench ladder and forecast d1536 (held out) and Mochi at H=0.

Usage: python fit_mix25.py <results dir> <out dir>

Capability is log10 training FLOPs from each run's logged `throughput/total_gflops` (tracker_metrics.jsonl), which
equals the repo's `_compute_flops` formula applied to the recorded config. Mochi's value is at step 390250, summed over
its 4K, 16K and 65K phases.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import (
    ForecastKind,
    HintMethod,
    LadderScores,
    ScoreCells,
    bootstrap_forecasts,
    fit_joint_law,
    fit_ladder,
)

# Logged throughput/total_gflops x 1e9 at the evaluated checkpoint.
TRAINING_FLOPS = {"d512": 1.00161e19, "d768": 5.48053e19, "d1024": 2.73590e20, "d1536": 1.83131e21}
MOCHI_CAPABILITY = float(np.log10(2.79981e24))
MOCHI_OBSERVED = 0.3766  # mochi_base_completion.csv: 658 problems x 32 trials, 95% CI [0.349, 0.406]
METHODS = {HintMethod.TRUNCATION: "truncation", HintMethod.MASKING: "masking"}


def capability(rung: str) -> float:
    return float(np.log10(TRAINING_FLOPS[rung]))


def load(results: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"passed": str}) for p in sorted(results.glob("mix25_d*.csv")) if p.stat().st_size]
    table = pd.concat(frames)
    table = table[table["passed"].notna()]
    table["rate"] = table["passed"].str.strip().map(lambda bits: bits.count("1") / len(bits))
    table["rung"] = table["model"].str.removeprefix("mix25_")
    table["hint"] = table["hint"].astype(float).round(1)
    table["problem_id"] = table["problem_id"].astype(int)
    return table.drop_duplicates(["rung", "method", "hint", "problem_id"])


def ladder(table: pd.DataFrame, rungs: list[str]) -> LadderScores:
    problems = sorted(table["problem_id"].unique())

    def cells(frame: pd.DataFrame) -> ScoreCells:
        wide = frame.pivot_table(index=["rung", "hint"], columns="problem_id", values="rate").reindex(columns=problems)
        wide = wide.dropna()
        caps = np.array([capability(rung) for rung, _ in wide.index])
        hints = np.array([hint for _, hint in wide.index])
        return ScoreCells(caps, hints, wide.to_numpy())

    subset = table[table["rung"].isin(rungs)]
    return LadderScores(
        unhinted=cells(subset[subset["method"] == "none"]),
        hinted={method: cells(subset[subset["method"] == name]) for method, name in METHODS.items()},
        bits_per_byte=None,
    )


def main() -> None:
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = load(results)
    rungs = ["d512", "d768", "d1024", "d1536"]
    observed = table[table["method"] == "none"].groupby("rung")["rate"].mean()
    print("unhinted accuracy:", {r: round(observed[r], 4) for r in rungs})
    print("capability (log10 FLOPs):", {r: round(capability(r), 2) for r in rungs}, "Mochi", round(MOCHI_CAPABILITY, 2))

    held_out = fit_ladder(ladder(table, rungs[:3])).forecasts(capability("d1536"))
    print("\nHeld-out d1536 at H=0, fitting d512-d1024; observed", round(observed["d1536"], 4))
    for kind, value in held_out.items():
        print(f"  {kind:18s} {value:.4f}  error {value - observed['d1536']:+.4f}")

    full = ladder(table, rungs)
    boot = bootstrap_forecasts(full, MOCHI_CAPABILITY, n_resamples=50, seed=0)
    print("\nMochi base OlympiadBench at H=0, fitting all four rungs (90% bootstrap over problems):")
    for kind in boot.point:
        lo, hi = boot.interval(kind, 0.9)
        print(f"  {kind:18s} {boot.point[kind]:.4f}  [{lo:.4f}, {hi:.4f}]  error {boot.point[kind] - MOCHI_OBSERVED:+.4f}")
    print(f"  observed           {MOCHI_OBSERVED:.4f}")

    fit = fit_ladder(full)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = dict(zip(rungs, plt.cm.viridis(np.linspace(0.1, 0.85, len(rungs)))))
    grid = np.linspace(0, 1, 101)
    for ax, (method, name) in zip(axes, METHODS.items()):
        params = fit.joint[method]
        for rung in rungs:
            cells = table[(table["rung"] == rung) & (table["method"].isin(["none", name]))]
            means = cells.groupby("hint")["rate"].mean()
            ax.scatter(means.index, means.values, color=colors[rung], s=18)
            ax.plot(grid, params.predict(capability(rung), grid), color=colors[rung], label=rung)
        ax.plot(grid, params.predict(MOCHI_CAPABILITY, grid), color="black", ls="--", label="Mochi (forecast)")
        ax.set_title(
            f"{name}: b1={params.capability_slope:.2f} b2={params.hint_slope:.2f} b0={params.intercept:.2f}"
        )
        ax.set_xlabel("hint strength H")
        ax.grid(color="#e4e3de", lw=0.6)
    axes[0].set_ylabel("OlympiadBench accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Mix25 hinted OlympiadBench: observed (dots) and joint-law fits on all four rungs (lines)")
    fig.tight_layout()
    fig.savefig(out / "mix25_olympiadbench_joint_fit.png", dpi=150)


if __name__ == "__main__":
    main()
