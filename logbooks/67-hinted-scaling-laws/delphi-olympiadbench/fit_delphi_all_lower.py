"""Fit Delphi 3e18-1e22 (every rung below the target) and forecast 1e23 across all hint levels."""
import sys
from dataclasses import replace
from pathlib import Path
import pandas as pd
sys.path.insert(0, sys.argv[1])
import fit_families as f

sp, out = Path(sys.argv[1]), Path(sys.argv[2])
t = f.load(sp)
fam = f.FAMILIES[0]
fam = replace(fam, fit=[*fam.fit, "delphi_1e22"], targets=["delphi_1e23"])
f.TARGET_COLORS = ["#ec4647"]
fit = f.fit_family(t, fam)
f.plot_family(t, fam, fit, out / "fit_delphi_all_lower_rungs.png")
summary = pd.DataFrame(f.summary_rows(t, fam, fit))
summary.to_csv(out / "forecast_summary_delphi_all_lower.csv", index=False)
for m in f.METHODS:
    p = fit["methods"][m]["params"]
    print(m, f"b1={p.capability_slope:.2f} b2={p.hint_slope:.2f} b0={p.intercept:.2f} A={p.upper:.2f}")
    pr = fit["methods"][m]["preds"]["delphi_1e23"]
    print(" H:", [f"{h:.1f}" for h in f.HINTS]); print(" fc:", pr["point"].round(3).tolist()); print(" lo:", pr["lo"].round(3).tolist()); print(" hi:", pr["hi"].round(3).tolist())
    print(" obs:", f.observed_curve(t, "delphi_1e23", m).round(3).tolist())
print(summary.round(3).to_string(index=False))
