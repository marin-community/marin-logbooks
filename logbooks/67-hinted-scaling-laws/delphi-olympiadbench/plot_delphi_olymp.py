"""Paper-style hinted OlympiadBench curves on the Delphi ladder: H on x, accuracy on y, one line per rung, per method.
Usage: python plot_delphi_olymp.py <results dir> <out png>"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXCLUDED = {2255, 2276, 2341}
FULL = 13818
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b", "#0a2c58", "#071f40"]
NAMES = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22", "1e23"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

src, out = Path(sys.argv[1]), Path(sys.argv[2])
frames = [pd.read_csv(p, dtype={"passed": str}) for p in sorted(src.glob("delphi_*.csv")) if p.stat().st_size > 0]
t = pd.concat(frames).dropna(subset=["passed"])
t["problem_id"] = t["problem_id"].astype(int)
t["hint"] = t["hint"].astype(float).round(1)
t = t.drop_duplicates(subset=["model", "method", "hint", "problem_id"], keep="last")
complete = t.groupby("model").size()
t = t[~t["problem_id"].isin(EXCLUDED)]
t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
for ax, (method, title) in zip(axes, [("truncation", "Truncation"), ("masking", "Masking")]):
    for color, name in zip(RAMP, NAMES):
        m = f"delphi_{name}"
        rows = t[(t["model"] == m) & t["method"].isin(["none", method])]
        if rows.empty:
            continue
        c = rows.groupby("hint")["rate"].agg(["mean", "std", "count"]).reset_index()
        c["half"] = 1.96 * c["std"].fillna(0) / np.sqrt(c["count"])
        partial = complete.get(m, 0) < FULL
        label = f"{name}" + (f" (partial, {complete.get(m, 0) / FULL:.0%})" if partial else "")
        ax.plot(c["hint"], c["mean"], "--" if partial else "-", marker="o", color=color, ms=4, lw=1.8, label=label)
        ax.fill_between(c["hint"], c["mean"] - c["half"], c["mean"] + c["half"], color=color, alpha=0.15, lw=0)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_xlabel("hint level H (0 = unhinted)")
    ax.set_xticks(np.round(np.arange(0, 1.01, 0.1), 1))
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("OlympiadBench accuracy (655 problems, 95% CI)")
axes[1].legend(frameon=False, fontsize=8, loc="upper left", title="Delphi compute (FLOPs)", title_fontsize=8)
fig.suptitle("Delphi ladder: hinted OlympiadBench by hint level", fontsize=11, x=0.02, ha="left", color=INK)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("wrote", out)
for name in NAMES:
    m = f"delphi_{name}"; r = t[t["model"] == m]
    g = lambda me, h: r[(r["method"] == me) & (r["hint"] == h)]["rate"].mean()
    print(name, complete.get(m, 0), f"H0 {g('none', 0.0):.3f} tr1 {g('truncation', 1.0):.3f} mk1 {g('masking', 1.0):.3f}")
