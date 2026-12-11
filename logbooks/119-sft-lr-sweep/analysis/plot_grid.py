"""Heatmaps of the Muon x Adam SFT LR grid: held-out SFT loss and replay loss per rung, one figure per ladder.

Usage: plot_grid.py sf|m25 <out.png>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
FRACS = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
RATIOS = [0.0625, 0.2308, 0.5, 1.0]
RATIO_NAMES = ["1/16", "1/4.33\n(pretrain)", "1/2", "1\n(Mochi)"]
WIDTHS = {"sf": [512, 768, 1024], "m25": [512, 768]}
TITLES = {
    "sf": "Snowflake Muon × Adam SFT LR grid (Mochi-aligned recipe, 10% of SFT stage, docs_v4; d1024 without the gradient clip)",
    "m25": "Mix25 Muon × Adam SFT LR grid (Mochi recipe, 18.8 SFT tokens / active param, docs_v1)",
}

rows = {(r["ladder"], r["label"]): r for r in map(json.loads, open(HERE / "summaries.jsonl"))}
# Snowflake d1024 ran the fixed recipe without the global clip (it runs out of memory on one node), under g_sfnc labels.
rows.update({(k[0], k[1].replace("g_sfnc_", "g_sf_")): v for k, v in list(rows.items()) if k[1].startswith("g_sfnc_")})


def label(ladder: str, width: int, frac: float, ratio: float) -> tuple[str, str]:
    if ladder == "sf":
        return "sf", f"g_sf_d{width}_mf{frac:g}_ar{ratio:.3g}"
    return "m25", f"g_m25_d{width}_lr{frac * 100:g}x_ar{ratio:g}"


def grid(ladder: str, width: int, key: str) -> np.ndarray:
    out = np.full((len(RATIOS), len(FRACS)), np.nan)
    for i, ratio in enumerate(RATIOS):
        for j, frac in enumerate(FRACS):
            row = rows.get(label(ladder, width, frac, ratio))
            if row:
                out[i, j] = row[key]
    return out


def main() -> None:
    ladder, out = sys.argv[1], Path(sys.argv[2])
    widths = WIDTHS[ladder]
    fig, axes = plt.subplots(2, len(widths), figsize=(6.2 * len(widths), 8.4), squeeze=False)
    for col, width in enumerate(widths):
        for r, (key, name, cmap) in enumerate(
            [("sft_mix", "Held-out SFT loss", "viridis_r"), ("replay", "Replay loss (retention)", "magma_r")]
        ):
            ax = axes[r][col]
            data = grid(ladder, width, key)
            if np.all(np.isnan(data)):
                ax.text(0.5, 0.5, "not scored yet", ha="center", va="center", transform=ax.transAxes, color="#666")
                ax.set_axis_off()
                ax.set_title(f"d{width}: {name}", loc="left", fontsize=11, fontweight="bold")
                continue
            finite = data[np.isfinite(data)]
            lo, hi = np.min(finite), np.percentile(finite, 85)
            im = ax.imshow(np.clip(data, lo, hi), cmap=cmap, aspect="auto", origin="lower")
            best = np.nanargmin(data) if key == "sft_mix" else None
            for i in range(len(RATIOS)):
                for j in range(len(FRACS)):
                    v = data[i, j]
                    if np.isnan(v):
                        ax.text(j, i, "–", ha="center", va="center", color="#999")
                        continue
                    shade = (min(v, hi) - lo) / max(hi - lo, 1e-9)
                    color = "white" if shade > 0.55 else "black"
                    weight = "bold" if best is not None and i * len(FRACS) + j == best else "normal"
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9, color=color, fontweight=weight)
            ax.set_xticks(range(len(FRACS)), [f"{f * 100:g}%" for f in FRACS])
            ax.set_yticks(range(len(RATIOS)), RATIO_NAMES)
            ax.set_xlabel("Muon LR, % of rung's peak pretraining Muon LR")
            if col == 0:
                ax.set_ylabel("Adam LR / Muon LR")
            ax.set_title(f"d{width}: {name}", loc="left", fontsize=11, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle(TITLES[ladder], x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.945, "Lower is better. Bold = lowest SFT loss. Colors clip at the 85th percentile so blow-ups "
             "don't wash out the scale; numbers are exact. '–' = not scored yet.", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
