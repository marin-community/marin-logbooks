"""Refit each recipe family on the leak-free scores, every rung below the target, and forecast the target.

Usage: python fit_v2.py <dir with fit_families.py> <staged v2 dir> <out dir> [family ...]
The staged dir holds res/delphi_*.csv and cmp/{mix25,snowflake}/*.csv from merge_v2.py.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, sys.argv[1])
import fit_families as f

stage, out = Path(sys.argv[2]), Path(sys.argv[3])
wanted = set(sys.argv[4:]) or {"Delphi", "Mix25", "Snowflake"}
out.mkdir(parents=True, exist_ok=True)
t = f.load(stage)
f.TARGET_COLORS = ["#ec4647"]
rows, params, curves = [], {}, {}
for fam in f.FAMILIES:
    if fam.name not in wanted:
        continue
    ladder = [m for m in fam.flops if m not in fam.targets] + [fam.targets[0]]
    if fam.name == "Delphi":
        ladder, target = [m for m in fam.flops if m != "delphi_1e23"], "delphi_1e23"
    else:
        target = fam.targets[1]
    spec = replace(fam, fit=ladder, targets=[target])
    fit = f.fit_family(t, spec)
    f.plot_family(t, spec, fit, out / f"v2_fit_{fam.name.lower()}.png")
    rows += f.summary_rows(t, spec, fit)
    params[fam.name] = {m: vars(fit["methods"][m]["params"]) for m in f.METHODS}
    curves[fam.name] = {m: {k: fit["methods"][m]["preds"][target][k].tolist() for k in ("point", "lo", "hi")} for m in f.METHODS}
    pd.DataFrame(rows).to_csv(out / f"v2_forecast_summary_{fam.name.lower()}.csv", index=False)
    (out / f"v2_params_{fam.name.lower()}.json").write_text(json.dumps({"params": params[fam.name], "target_curve": curves[fam.name]}, indent=1, default=float))
    rows = []
    print(fam.name, {m: {k: round(float(v), 3) for k, v in params[fam.name][m].items()} for m in f.METHODS})
    print(pd.read_csv(out / f"v2_forecast_summary_{fam.name.lower()}.csv").round(3).to_string(index=False))
