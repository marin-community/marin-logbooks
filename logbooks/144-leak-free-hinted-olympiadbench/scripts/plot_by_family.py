"""Delphi vs Mix25 vs Snowflake on hinted OlympiadBench by training compute, at H=0, truncation H=1 and masking H=1."""
import glob, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
SP = sys.argv[1]
EX = {2255, 2276, 2341}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
def load(paths):
    t = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in paths]).dropna(subset=["passed"])
    t["problem_id"] = t["problem_id"].astype(int); t["hint"] = t["hint"].astype(float).round(1)
    t = t.drop_duplicates(subset=["model", "method", "hint", "problem_id"], keep="last")
    t = t[~t["problem_id"].isin(EX)]
    t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
    return t
data = load(glob.glob(f"{SP}/res/*.csv") + glob.glob(f"{SP}/cmp/mix25-olympiadbench/*.csv") + glob.glob(f"{SP}/cmp/snowflake-olympiadbench/*.csv"))
LADDERS = [
    ("Delphi", "#257de0", [(f"delphi_{n}", float(n)) for n in ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22", "1e23"]], None),
    ("Mix25", "#f47230", [("mix25_d512", 1.0e19), ("mix25_d768", 5.5e19), ("mix25_d1024", 2.7e20), ("mix25_d1536", 1.8e21)], ("mochi_base_completion", 2.8e24, "Mochi base")),
    ("Snowflake", "#00a888", [("snowflake_d512", 1.6e20), ("snowflake_d768", 8.7e20), ("snowflake_d1024", 1.2e21)], ("snowball_base", 1.7e23, "Snowball base")),
]
CELLS = [("none", 0.0, "Unhinted (H=0)"), ("truncation", 1.0, "Truncation, H=1"), ("masking", 1.0, "Masking, H=1")]
def cell(model, method, hint):
    x = data[(data["model"] == model) & (data["method"] == method) & (data["hint"] == hint)]["rate"]
    return (x.mean(), 1.96 * x.std() / np.sqrt(len(x))) if len(x) else (np.nan, np.nan)
fig, axes = plt.subplots(len(LADDERS), 3, figsize=(13, 10.5), sharex=True)
for row, (name, color, rungs, big) in zip(axes, LADDERS):
    for ax, (method, hint, title) in zip(row, CELLS):
        xs = [f for _, f in rungs]; ys = [cell(m, method, hint) for m, _ in rungs]
        mean = np.array([y[0] for y in ys]); half = np.array([y[1] for y in ys])
        ax.plot(xs, mean, "-o", color=color, lw=2, ms=6, mec="white", mew=1, label=f"{name} rungs")
        ax.fill_between(xs, mean - half, mean + half, color=color, alpha=0.15, lw=0)
        if big:
            m, f, label = big; y, h = cell(m, method, hint)
            if not np.isnan(y):
                ax.errorbar([f], [y], yerr=[h], fmt="*", ms=14, color=color, mec=INK, mew=0.8, ecolor=color, capsize=3, label=label)
        ax.set_xscale("log"); ax.set_title(f"{name}: {title}", loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    row[0].set_ylabel("accuracy (655 problems, 95% CI)")
    row[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[0][0].set_xlim(2e18, 6e24)
for ax in axes[-1]:
    ax.set_xlabel("training compute (FLOPs)")
fig.suptitle("Hinted OlympiadBench by training compute, one row per recipe family", fontsize=11, x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=200); print("wrote", sys.argv[2])
