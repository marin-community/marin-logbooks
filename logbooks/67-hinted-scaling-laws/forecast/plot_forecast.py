"""Headline figure: unhinted accuracy against training compute for one recipe family, with each method's
H = 0 forecast curve extended to the family's largest model and 90% intervals at that model.

Usage: python plot_forecast.py [--by-width] <forecasts_h0.csv> <forecast_curves.json> <family> [<family> ...] <out png>
With --by-width the x-axis is model hidden dimension. The laws are still fitted in training FLOPs: each model sits at
its own width, and the curves are drawn by interpolating log FLOPs against log width through the rungs and the target.
Each family gets its own row with its own axes.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BY_WIDTH = "--by-width" in sys.argv
argv = [a for a in sys.argv if a != "--by-width"]
table, curves, out = pd.read_csv(argv[1]), json.load(open(argv[2])), argv[-1]
families = argv[3:-1]
WIDTHS = {
    "Mix25": {"mix25_d512": 512, "mix25_d768": 768, "mix25_d1024": 1024, "mix25_d1536": 1536, "target": 6144},
    "Snowflake": {"snowflake_d512": 512, "snowflake_d768": 768, "snowflake_d1024": 1024, "target": 2560},
    "Snowflake SFT": {"snowflake_sft_d512": 512, "snowflake_sft_d768": 768, "snowflake_sft_d1024": 1024, "target": 2560},
    "Mochiko SFT": {"mochiko_sft_d512": 512, "mochiko_sft_d768": 768, "mochiko_sft_d1024": 1024, "mochiko_sft_d1536": 1536, "target": 6144},
    "Mix25 SFT": {"mix25_sft_d512": 512, "mix25_sft_d768": 768, "mix25_sft_d1024": 1024, "mix25_sft_d1536": 1536, "target": 6144},
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {
    "masking": ("#257de0", "-", "Masking law"),
    "truncation": ("#f47230", "-", "Truncation law"),
    "hinted_ensemble": ("#008a17", "-", "Hinted ensemble"),
    "sigmoid_baseline": ("#666666", "--", "Sigmoid on unhinted scores"),
}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def draw(ax, family):
    c, t = curves[family], table[table["family"] == family].set_index("kind")
    cap = c["target"][0]
    if BY_WIDTH:
        widths = WIDTHS[family]
        knots = sorted([(c["rungs"][m][0], np.log10(w)) for m, w in widths.items() if m != "target"] + [(cap, np.log10(widths["target"]))])
        to_x = lambda logf: 10 ** np.interp(logf, [k[0] for k in knots], [k[1] for k in knots])
        keep = (np.array(c["grid"]) >= knots[0][0]) & (np.array(c["grid"]) <= cap)
        spread = 0.012
    else:
        to_x = lambda logf: 10 ** np.asarray(logf, dtype=float)
        keep = np.ones(len(c["grid"]), dtype=bool)
        spread = 0.09
    grid = to_x(np.array(c["grid"])[keep])
    for kind, (color, ls, label) in STYLE.items():
        row = t.loc[kind]
        ax.plot(grid, np.array(c[kind])[keep], ls, color=color, lw=2, label=f"{label}: {row['forecast']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]")
    _, obs, half = c["target"]
    x_target = float(to_x(cap))
    for off, (kind, (color, _, _)) in zip(np.linspace(-spread, spread, len(STYLE)), STYLE.items()):
        row = t.loc[kind]
        ax.errorbar([x_target * 10 ** off], [row["forecast"]], yerr=[[row["forecast"] - row["lo"]], [row["hi"] - row["forecast"]]],
                    fmt="D", ms=7, color=color, mec="white", mew=1, capsize=4, lw=1.6)
    xs, ys = zip(*c["rungs"].values())
    ax.plot(to_x(np.array(xs)), ys, "o", color=INK, ms=6, label="Fitted rungs, observed")
    ax.errorbar([x_target], [obs], yerr=[half], fmt="*", ms=18, color="#f2a600", mec=INK, mew=0.9, ecolor=INK, capsize=4,
                label=f"{c['target_label']}, observed {obs:.2f}", zorder=5)
    ax.set_xscale("log")
    if BY_WIDTH:
        ticks = sorted(WIDTHS[family].values())
        ax.set_xticks(ticks, [f"d{w}" for w in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] * 0.88, ticks[-1] * 1.14)
    ax.set_ylabel("unhinted OlympiadBench accuracy")
    ax.set_ylim(-0.02, max(0.7, t["hi"].max() + 0.05))
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", title="Forecast at the target, 90% interval", title_fontsize=9, alignment="left")
    ax.set_title(f"{family} ladder: forecasting {c['target_label']} from {int(t['fitted_rungs'].iloc[0])} smaller rungs".replace("SFT ladder", "ladder after SFT"), loc="left", fontsize=12, color=INK)


fig, axes = plt.subplots(len(families), 1, figsize=(9.6, 5.0 * len(families)), squeeze=False)
for ax, family in zip(axes[:, 0], families):
    draw(ax, family)
    ax.set_xlabel("model hidden dimension" if BY_WIDTH else "training compute (FLOPs)")
fig.tight_layout()
fig.savefig(out, dpi=200)
