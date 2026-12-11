"""Forecast table for the #125 Mix25 runs: held-out SFT loss after SFT / before, per recipe, tier and seed, with a
per-seed power-law forecast in width to the hero (d6144).

Usage: m25_table.py <dir with score CSVs> [recipe]. CSVs are named <recipe>-d<W>-u<N>-s<seed>.csv, base scores
h_d<W>_base.csv and #119's full-budget seed 0 h_d<W>_lr1x.csv. Columns: set, id, tokens, nll.
"""

import csv
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

WIDTHS = (512, 768, 1024, 1536)
HERO_WIDTH = 6144
# Updates per rung for each tier: half, short, double, and the rung's full SFT budget.
TIERS = {"0.5x": (15, 45, 120, 345), "1x": (30, 90, 240, 690), "2x": (60, 180, 480, 1380), "full": (93, 271, 725, 2153)}
# Mochi held-out SFT loss from marin-logbooks#121: base step 393491 and the full 10.05 SFT, step 400407.
HERO_BASE, HERO_M1 = 0.5951, 0.3013


def sft_loss(path: pathlib.Path) -> float:
    nll = tokens = 0.0
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if row["set"].startswith("sft/"):
                nll += float(row["nll"])
                tokens += int(row["tokens"])
    return nll / tokens


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    recipe = sys.argv[2] if len(sys.argv) > 2 else "m1"
    base = {w: sft_loss(root / f"h_d{w}_base.csv") for w in WIDTHS}
    scores: dict[tuple[int, int, int], float] = {}
    for path in root.glob(f"{recipe}-d*-u*-s*.csv"):
        w, n, s = map(int, re.fullmatch(rf"{recipe}-d(\d+)-u(\d+)-s(\d+)", path.stem).groups())
        scores[w, n, s] = sft_loss(path)
    if recipe == "m1":
        for w, n in zip(WIDTHS, TIERS["full"]):
            path = root / f"h_d{w}_lr1x.csv"
            if path.exists():
                scores[w, n, 0] = sft_loss(path)
    print("base SFT loss: " + "  ".join(f"d{w} {base[w]:.4f}" for w in WIDTHS))
    print(f"hero measured ratio (M1 full budget): {HERO_M1 / HERO_BASE:.3f}\n")
    print("| Recipe | Tier | Seed | " + " | ".join(f"d{w}" for w in WIDTHS) + " | d6144 forecast |")
    print("|---|---|---|" + "---:|" * (len(WIDTHS) + 1))
    forecasts = defaultdict(list)
    for tier, updates in TIERS.items():
        for seed in (0, 1, 2):
            ratios = [scores.get((w, n, seed)) for w, n in zip(WIDTHS, updates)]
            ratios = [None if r is None else r / base[w] for r, w in zip(ratios, WIDTHS)]
            have = [(w, r) for w, r in zip(WIDTHS, ratios) if r is not None]
            if not have:
                continue
            forecast = ""
            if len(have) >= 3:
                slope, intercept = np.polyfit(np.log([w for w, _ in have]), np.log([r for _, r in have]), 1)
                value = float(np.exp(intercept + slope * np.log(HERO_WIDTH)))
                forecasts[tier].append(value)
                forecast = f"{value:.3f}" + ("" if len(have) == len(WIDTHS) else f" ({len(have)} rungs)")
            cells = " | ".join("" if r is None else f"{r:.3f}" for r in ratios)
            print(f"| {recipe} | {tier} | {seed} | {cells} | {forecast} |")
    print()
    for tier, values in forecasts.items():
        spread = f" ± {np.std(values, ddof=1):.3f}" if len(values) > 1 else ""
        print(f"{tier}: forecast {np.mean(values):.3f}{spread} over {len(values)} seed(s)")


if __name__ == "__main__":
    main()
