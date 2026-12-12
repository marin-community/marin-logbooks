"""Refit Mix25 and Snowflake on every ladder rung and forecast their big models (Mochi base, Snowball base)."""
import sys
from dataclasses import replace
from pathlib import Path
import pandas as pd
sys.path.insert(0, sys.argv[1])
import fit_families as f

sp, out = Path(sys.argv[1]), Path(sys.argv[2])
t = f.load(sp)
rows = []
for fam in f.FAMILIES[1:]:
    ladder = [m for m in fam.flops if m not in fam.targets] + [fam.targets[0]]
    big = replace(fam, fit=ladder, targets=[fam.targets[1]])
    fit = f.fit_family(t, big)
    f.plot_family(t, big, fit, out / f"fit_{fam.name.lower()}_all_rungs.png")
    rows += f.summary_rows(t, big, fit)
    for m in f.METHODS:
        p = fit["methods"][m]["params"]
        print(fam.name, m, f"b1={p.capability_slope:.2f} b2={p.hint_slope:.2f} b0={p.intercept:.2f} A={p.upper:.2f}")
summary = pd.DataFrame(rows)
summary.to_csv(out / "forecast_summary_all_rungs.csv", index=False)
print(summary.round(3).to_string(index=False))
