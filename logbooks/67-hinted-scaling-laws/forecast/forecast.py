"""Forecast each recipe family's largest model at H = 0 from its smaller rungs: masking law, truncation law,
their ensemble and the unhinted sigmoid baseline, with 90% problem-bootstrap intervals.

Usage: python forecast.py <dir with fit_families.py> <score dir> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
import fit_families as f
from marin.scaling_laws.hinted_fit import ForecastKind, HintMethod, LadderScores, ScoreCells, bootstrap_forecasts, fit_ladder

scores, out = f.load(Path(sys.argv[2])), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
problems = sorted(scores["problem_id"].unique())
TARGETS = {"Delphi": "delphi_1e23", "Mix25": "mochi_base_completion", "Snowflake": "snowball_base"}
KINDS = [ForecastKind.MASKING, ForecastKind.TRUNCATION, ForecastKind.HINTED_ENSEMBLE, ForecastKind.SIGMOID_BASELINE]


def cells(models, flops, method):
    rows = scores[scores["model"].isin(models) & (scores["method"] == method)]
    wide = rows.pivot_table(index=["model", "hint"], columns="problem_id", values="rate").reindex(columns=problems).dropna()
    caps = np.array([np.log10(flops[m]) for m, _ in wide.index])
    order = np.argsort(caps, kind="stable")
    return ScoreCells(caps[order], np.array([h for _, h in wide.index])[order], wide.to_numpy()[order])


rows, curves = [], {}
for fam in f.FAMILIES:
    target = TARGETS[fam.name]
    rungs = [m for m in fam.flops if m != target and not m.startswith(("mochi", "snowball"))]
    ladder = LadderScores(
        unhinted=cells(rungs, fam.flops, "none"),
        hinted={HintMethod.TRUNCATION: cells(rungs, fam.flops, "truncation"), HintMethod.MASKING: cells(rungs, fam.flops, "masking")},
        bits_per_byte=None,
    )
    cap = float(np.log10(fam.flops[target]))
    boot = bootstrap_forecasts(ladder, cap, n_resamples=200, seed=0)
    observed = scores[(scores["model"] == target) & (scores["method"] == "none")]["rate"]
    obs, half = float(observed.mean()), float(1.96 * observed.std() / np.sqrt(len(observed)))
    for kind in KINDS:
        lo, hi = boot.interval(kind, 0.9)
        rows.append({"family": fam.name, "target": fam.labels[target], "fitted_rungs": len(rungs), "kind": kind.value,
                     "forecast": boot.point[kind], "lo": lo, "hi": hi, "observed": obs, "observed_half": half,
                     "error": boot.point[kind] - obs})
    fit = fit_ladder(ladder)
    grid = np.linspace(min(np.log10(v) for v in fam.flops.values()) - 0.3, cap + 0.3, 200)
    masking, truncation = fit.joint[HintMethod.MASKING].predict(grid, 0.0), fit.joint[HintMethod.TRUNCATION].predict(grid, 0.0)
    rung_obs = {m: [float(np.log10(fam.flops[m])), float(scores[(scores["model"] == m) & (scores["method"] == "none")]["rate"].mean())] for m in rungs}
    curves[fam.name] = {"grid": grid.tolist(), "masking": np.asarray(masking).tolist(), "truncation": np.asarray(truncation).tolist(),
                        "hinted_ensemble": ((np.asarray(masking) + np.asarray(truncation)) / 2).tolist(),
                        "sigmoid_baseline": np.asarray(fit.sigmoid_baseline.predict(grid)).tolist(),
                        "rungs": rung_obs, "target": [cap, obs, half], "target_label": fam.labels[target]}
table = pd.DataFrame(rows)
table.to_csv(out / "forecasts_h0.csv", index=False)
(out / "forecast_curves.json").write_text(json.dumps(curves))
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
