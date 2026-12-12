"""Per-recipe-family hinted scaling laws on OlympiadBench: acc = f(H, C), fitted on small rungs, forecasting large ones.

For each family (Delphi, Mix25, Snowflake) and each hint method, fit the paper's joint law
acc(C, H) = max(F, L + (A - L) * sigmoid(b1 * (C - 20) + b2 * H + b0)) with marin.scaling_laws.hinted_fit on the
fitted rungs' unhinted and hinted cells, then forecast the held-out targets over the whole hint range. Intervals are
90% bootstraps over problems (one draw shared by every cell). C = log10 training FLOPs.

Usage: python fit_families.py <scratchpad dir> <out dir>
"""

import glob
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import fit_joint_law, fit_sigmoid_baseline

EXCLUDED = {2255, 2276, 2341}
HINTS = np.round(np.arange(0, 1.01, 0.1), 1)
METHODS = ["truncation", "masking"]
N_BOOT = 100
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
FIT_RAMP = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac"]
TARGET_COLORS = ["#f47230", "#ec4647"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


@dataclass(frozen=True)
class Family:
    name: str
    flops: dict[str, float]
    fit: list[str]
    targets: list[str]
    labels: dict[str, str]


DELPHI_NAMES = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22", "1e23"]
FAMILIES = [
    Family(
        "Delphi",
        {f"delphi_{n}": float(n) for n in DELPHI_NAMES},
        [f"delphi_{n}" for n in DELPHI_NAMES[:10]],
        ["delphi_1e22", "delphi_1e23"],
        {f"delphi_{n}": n for n in DELPHI_NAMES},
    ),
    Family(
        "Mix25",
        {"mix25_d512": 1.00161e19, "mix25_d768": 5.48053e19, "mix25_d1024": 2.73590e20, "mix25_d1536": 1.83131e21,
         "mochi_base_completion": 2.79981e24},
        ["mix25_d512", "mix25_d768", "mix25_d1024"],
        ["mix25_d1536", "mochi_base_completion"],
        {"mix25_d512": "d512", "mix25_d768": "d768", "mix25_d1024": "d1024", "mix25_d1536": "d1536", "mochi_base_completion": "Mochi base"},
    ),
    Family(
        "Snowflake",
        {"snowflake_d512": 1.5639e20, "snowflake_d768": 8.7136e20, "snowflake_d1024": 1.2120e21, "snowball_base": 1.650e23},
        ["snowflake_d512", "snowflake_d768"],
        ["snowflake_d1024", "snowball_base"],
        {"snowflake_d512": "d512", "snowflake_d768": "d768", "snowflake_d1024": "d1024", "snowball_base": "Snowball base"},
    ),
]


def load(sp: Path) -> pd.DataFrame:
    paths = glob.glob(f"{sp}/res/*.csv") + glob.glob(f"{sp}/cmp/*/*.csv")
    t = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in paths]).dropna(subset=["passed"])
    t["problem_id"] = t["problem_id"].astype(int)
    t["hint"] = t["hint"].astype(float).round(1)
    t = t[~t["problem_id"].isin(EXCLUDED)].drop_duplicates(["model", "method", "hint", "problem_id"], keep="last")
    t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
    return t


def cell_matrix(t: pd.DataFrame, models: list[str], method: str, flops: dict[str, float], problems: list[int]):
    """Rows: (model, hint) cells of the unhinted run plus this method's hinted runs. Columns: problems."""
    rows = t[t["model"].isin(models) & t["method"].isin(["none", method])]
    wide = rows.pivot_table(index=["model", "hint"], columns="problem_id", values="rate").reindex(columns=problems).dropna()
    caps = np.array([np.log10(flops[m]) for m, _ in wide.index])
    hints = np.array([h for _, h in wide.index])
    return wide, caps, hints


def observed_curve(t: pd.DataFrame, model: str, method: str) -> pd.Series:
    rows = t[(t["model"] == model) & t["method"].isin(["none", method])]
    return rows.groupby("hint")["rate"].mean()


def fit_family(t: pd.DataFrame, fam: Family, seed: int = 0) -> dict:
    problems = sorted(t["problem_id"].unique())
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(problems), len(problems)) for _ in range(N_BOOT)]
    out = {"methods": {}}
    for method in METHODS:
        wide, caps, hints = cell_matrix(t, fam.fit, method, fam.flops, problems)
        scores = wide.to_numpy()
        params = fit_joint_law(caps, hints, scores.mean(axis=1))
        boot = [fit_joint_law(caps, hints, scores[:, d].mean(axis=1)) for d in draws]
        preds = {}
        for target in fam.targets:
            c = np.log10(fam.flops[target])
            samples = np.array([b.predict(c, HINTS) for b in boot])
            preds[target] = {"point": params.predict(c, HINTS), "lo": np.quantile(samples, 0.05, axis=0), "hi": np.quantile(samples, 0.95, axis=0)}
        out["methods"][method] = {"params": params, "preds": preds}
    unhinted, caps0, _ = cell_matrix(t, fam.fit, "none", fam.flops, problems)
    sigmoid = fit_sigmoid_baseline(caps0, unhinted.to_numpy().mean(axis=1))
    out["sigmoid"] = {target: float(sigmoid.predict(np.log10(fam.flops[target]))) for target in fam.targets}
    return out


def plot_family(t: pd.DataFrame, fam: Family, fit: dict, path: Path) -> None:
    grid = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    ramp = [FIT_RAMP[round(i)] for i in np.linspace(2, len(FIT_RAMP) - 1, len(fam.fit))]
    for ax, method in zip(axes, METHODS):
        params = fit["methods"][method]["params"]
        for color, model in zip(ramp, fam.fit):
            obs = observed_curve(t, model, method)
            ax.plot(grid, params.predict(np.log10(fam.flops[model]), grid), color=color, lw=1.6)
            ax.plot(obs.index, obs.values, "o", color=color, ms=4, label=f"{fam.labels[model]} (fitted)")
        for color, target in zip(TARGET_COLORS, fam.targets):
            pred = fit["methods"][method]["preds"][target]
            ax.fill_between(HINTS, pred["lo"], pred["hi"], color=color, alpha=0.15, lw=0)
            ax.plot(HINTS, pred["point"], "--", color=color, lw=2, label=f"{fam.labels[target]} forecast")
            obs = observed_curve(t, target, method)
            ax.plot(obs.index, obs.values, "o", mfc="white", mec=color, mew=1.8, ms=6, label=f"{fam.labels[target]} observed")
        ax.set_title(f"{method.capitalize()}:  b1={params.capability_slope:.2f}  b2={params.hint_slope:.2f}  b0={params.intercept:.2f}  "
                     f"A={params.upper:.2f}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("hint level H (0 = unhinted)")
        ax.set_xticks(HINTS)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("OlympiadBench accuracy (655 problems)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fitted = ", ".join(fam.labels[m] for m in fam.fit)
    fig.suptitle(f"{fam.name}: joint law fitted on {fitted}; dashed lines forecast the held-out models (90% bootstrap)",
                 fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summary_rows(t: pd.DataFrame, fam: Family, fit: dict) -> list[dict]:
    rows = []
    for target in fam.targets:
        for method in METHODS:
            obs = observed_curve(t, target, method)
            pred = fit["methods"][method]["preds"][target]
            idx = [i for i, h in enumerate(HINTS) if h in obs.index]
            err = pred["point"][idx] - obs.loc[HINTS[idx]].to_numpy()
            rows.append({
                "family": fam.name, "target": fam.labels[target], "method": method,
                "observed_h0": float(obs.loc[0.0]), "forecast_h0": float(pred["point"][0]),
                "forecast_h0_lo": float(pred["lo"][0]), "forecast_h0_hi": float(pred["hi"][0]),
                "observed_h1": float(obs.loc[1.0]) if 1.0 in obs.index else None,
                "forecast_h1": float(pred["point"][-1]),
                "surface_mae": float(np.abs(err).mean()) if len(idx) > 1 else None,
                "sigmoid_h0": fit["sigmoid"][target],
            })
    return rows


def rolling_delphi(t: pd.DataFrame, fam: Family) -> pd.DataFrame:
    """Fit Delphi's first k rungs and forecast the next rung up and 1e23, at H=0 and at H=1."""
    problems = sorted(t["problem_id"].unique())
    order = [f"delphi_{n}" for n in DELPHI_NAMES]
    rows = []
    for k in range(4, 12):
        fitted = order[:k]
        for method in METHODS:
            wide, caps, hints = cell_matrix(t, fitted, method, fam.flops, problems)
            params = fit_joint_law(caps, hints, wide.to_numpy().mean(axis=1))
            for target in sorted({order[k], "delphi_1e23"}):
                obs = observed_curve(t, target, method)
                c = np.log10(fam.flops[target])
                rows.append({"k": k, "top_fitted": fam.labels[fitted[-1]], "method": method, "target": fam.labels[target],
                             "forecast_h0": float(params.predict(c, 0.0)), "observed_h0": float(obs.loc[0.0]),
                             "forecast_h1": float(params.predict(c, 1.0)), "observed_h1": float(obs.loc[1.0])})
    return pd.DataFrame(rows)


def plot_rolling(roll: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    target = roll[roll["target"] == "1e23"]
    for ax, (col, obs_col, title) in zip(axes, [("forecast_h0", "observed_h0", "Delphi 1e23, unhinted (H=0)"),
                                                 ("forecast_h1", "observed_h1", "Delphi 1e23, full hint (H=1)")]):
        for method, color in zip(METHODS, ["#f47230", "#257de0"]):
            r = target[target["method"] == method]
            ax.plot(r["k"], r[col], "-o", color=color, lw=2, ms=6, mec="white", label=f"{method} law forecast")
            if col == "forecast_h1":
                ax.axhline(r[obs_col].iloc[0], color=color, ls=":", lw=1.4, label=f"observed ({method})")
            elif method == METHODS[0]:
                ax.axhline(r[obs_col].iloc[0], color=INK, ls=":", lw=1.4, label="observed")
        ticks = target.drop_duplicates("k")
        ax.set_xticks(ticks["k"], [f"{k}\n≤{t}" for k, t in zip(ticks["k"], ticks["top_fitted"])], fontsize=8)
        ax.set_xlabel("rungs fitted (top fitted rung)")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="center right")
    axes[0].set_ylabel("OlympiadBench accuracy")
    fig.suptitle("Forecasting Delphi 1e23 from its first k rungs", fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    sp, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t = load(sp)
    rows, params = [], {}
    for fam in FAMILIES:
        fit = fit_family(t, fam)
        plot_family(t, fam, fit, out / f"fit_{fam.name.lower()}.png")
        rows += summary_rows(t, fam, fit)
        params[fam.name] = {m: vars(fit["methods"][m]["params"]) for m in METHODS}
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "forecast_summary.csv", index=False)
    (out / "params.json").write_text(json.dumps(params, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(json.dumps(params, indent=1, default=lambda x: round(float(x), 3)))
    roll = rolling_delphi(t, FAMILIES[0])
    roll.to_csv(out / "delphi_rolling.csv", index=False)
    print(roll.round(3).to_string(index=False))
    plot_rolling(roll, out / "fit_delphi_rolling.png")


if __name__ == "__main__":
    main()
