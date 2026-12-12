"""Next-action hint curves split by SWE-bench Pro 200 resolve-rate tercile, one figure per hint method.

Each figure has three panels (low, middle, high resolve rate). Models with a resolve rate are split into
terciles; our ladder rungs and Snowball SFT 10.05, which have none, are drawn in grey in every panel for reference.
Command A Plus is left out (invalid run: 70% empty replies).

Usage: python plot_terciles.py <model_cells.csv> <out dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESOLVE = {
    "api_glm": ("GLM 5.3 Flash", 0.980), "api_deepseek": ("DeepSeek V4.1 Flash (trace source)", 0.970),
    "api_beam": ("Beam 1.0", 0.955), "api_mistral": ("Mistral Large 4", 0.950),
    "api_inkling": ("Inkling 2 Small", 0.945), "api_k2": ("K2 Horizon", 0.915),
    "api_muse": ("Muse Glimmer 30B", 0.860), "api_nemotron": ("Nemotron 3.5 Super", 0.786),
    "api_qwen": ("Qwen 3.8 27B", 0.732), "api_gemma": ("Gemma 4 31B", 0.602),
    "mochi_sft": ("Mochi-SFT", 0.519), "api_trinity": ("Trinity Large Thinking", 0.510),
    "api_granite": ("Granite 4.2 30B", 0.373), "api_snowball01": ("Snowball v0.1", 0.205),
}
REFERENCE = ["sft_d512", "sft_d768", "sft_d1024", "sft_d1536", "snowflake_sft_d512", "snowflake_sft_d768", "snowball_sft"]
OURS = {"mochi_sft", "api_snowball01"}
GRID = "#e4e3de"


def curve(table: pd.DataFrame, model: str, method: str) -> pd.DataFrame:
    rows = table[(table["model"] == model) & table["method"].isin(["none", method])]
    return rows.sort_values("H")


def main() -> None:
    table = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2])
    ranked = sorted(RESOLVE, key=lambda m: RESOLVE[m][1])
    bins = [list(b) for b in np.array_split(ranked, 3)]
    titles = ["Low resolve rate", "Middle resolve rate", "High resolve rate"]
    for method in ("truncation", "masking"):
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
        for ax, models, title in zip(axes, bins, titles, strict=True):
            for ref in REFERENCE:
                c = curve(table, ref, method)
                ax.plot(c["H"], c["f1"], color="#b9b8b2", lw=1.1, zorder=1)
            ax.plot([], [], color="#b9b8b2", lw=1.1, label="Our ladder rungs and Snowball SFT 10.05")
            colors = plt.cm.viridis(np.linspace(0.08, 0.88, len(models)))
            for color, model in zip(colors, models, strict=True):
                name, rate = RESOLVE[model]
                c = curve(table, model, method)
                ls = "--" if model in OURS or model == "api_deepseek" else "-"
                marker = "*" if model in OURS else "o"
                ax.plot(c["H"], c["f1"], ls, marker=marker, ms=9 if model in OURS else 4.5, lw=2, color=color,
                        label=f"{name} ({rate:.2f})", zorder=3)
                ax.fill_between(c["H"], c["f1_lo"], c["f1_hi"], color=color, alpha=0.13, lw=0, zorder=2)
            lo, hi = RESOLVE[models[0]][1], RESOLVE[models[-1]][1]
            ax.set_title(f"{title}: {lo:.2f}–{hi:.2f}", fontsize=11, loc="left")
            ax.set_xlabel("Hint level H (share of the target command revealed)")
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylim(0, 1)
            ax.grid(color=GRID, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        axes[0].set_ylabel("Next-action token F1 (387 items, 95% CI)")
        fig.suptitle(
            f"Next-action F1 by hint level — {method} hints — models grouped by SWE-bench Pro 200 resolve-rate tercile",
            fontsize=12, x=0.01, ha="left",
        )
        fig.tight_layout()
        path = out / f"hint_curves_terciles_{method}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
