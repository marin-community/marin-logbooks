"""Forecast a family's SFT-stage target from its SFT-stage rungs (unhinted OlympiadBench accuracy).

The laws are fitted in log10 training FLOPs on every rung in the config; the target is held out.

Usage: python forecast_stage.py <dir with fit_families.py> <config json> <out dir>
Config: {"family", "name", "target", "flops": {label: flops}, "labels": {rung label: display}, "sources": [csv globs]}.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
import fit_families as f
from marin.scaling_laws.hinted_fit import ForecastKind, HintMethod, LadderScores, ScoreCells, bootstrap_forecasts, fit_ladder

cfg, out = json.load(open(sys.argv[2])), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
FAMILY, FLOPS, LABELS, TARGET, NAME = cfg["family"], cfg["flops"], cfg["labels"], cfg["target"], cfg["name"]
paths = [p for g in cfg["sources"] for p in glob.glob(g)]
t = pd.concat([pd.read_csv(p, dtype={"passed": str}) for p in paths]).dropna(subset=["passed"])
t["problem_id"] = t["problem_id"].astype(int)
t["hint"] = t["hint"].astype(float).round(1)
t = t[t["model"].isin(FLOPS)]
t = t[~t["problem_id"].isin(f.EXCLUDED)].drop_duplicates(["model", "method", "hint", "problem_id"], keep="last")
t["rate"] = t["passed"].str.strip().map(lambda b: b.count("1") / len(b))
problems = sorted(t["problem_id"].unique())
rungs = list(LABELS)


def cells(method):
    rows = t[t["model"].isin(rungs) & (t["method"] == method)]
    wide = rows.pivot_table(index=["model", "hint"], columns="problem_id", values="rate").reindex(columns=problems).dropna()
    caps = np.array([np.log10(FLOPS[m]) for m, _ in wide.index])
    order = np.argsort(caps, kind="stable")
    return ScoreCells(caps[order], np.array([h for _, h in wide.index])[order], wide.to_numpy()[order])


ladder = LadderScores(unhinted=cells("none"), hinted={HintMethod.TRUNCATION: cells("truncation"), HintMethod.MASKING: cells("masking")}, bits_per_byte=None)
cap = float(np.log10(FLOPS[TARGET]))
boot = bootstrap_forecasts(ladder, cap, n_resamples=200, seed=0)
observed = t[(t["model"] == TARGET) & (t["method"] == "none")]["rate"]
obs, half = float(observed.mean()), float(1.96 * observed.std() / np.sqrt(len(observed)))
rows = []
for kind in [ForecastKind.MASKING, ForecastKind.TRUNCATION, ForecastKind.HINTED_ENSEMBLE, ForecastKind.SIGMOID_BASELINE]:
    lo, hi = boot.interval(kind, 0.9)
    rows.append({"family": FAMILY, "target": NAME, "fitted_rungs": len(rungs), "kind": kind.value, "forecast": boot.point[kind],
                 "lo": lo, "hi": hi, "observed": obs, "observed_half": half, "error": boot.point[kind] - obs})
fit = fit_ladder(ladder)
grid = np.linspace(np.log10(FLOPS[rungs[0]]) - 0.3, cap + 0.3, 200)
masking, truncation = np.asarray(fit.joint[HintMethod.MASKING].predict(grid, 0.0)), np.asarray(fit.joint[HintMethod.TRUNCATION].predict(grid, 0.0))
curves = {FAMILY: {"grid": grid.tolist(), "masking": masking.tolist(), "truncation": truncation.tolist(),
                        "hinted_ensemble": ((masking + truncation) / 2).tolist(), "sigmoid_baseline": np.asarray(fit.sigmoid_baseline.predict(grid)).tolist(),
                        "rungs": {m: [float(np.log10(FLOPS[m])), float(t[(t["model"] == m) & (t["method"] == "none")]["rate"].mean())] for m in rungs},
                        "target": [cap, obs, half], "target_label": NAME}}
table = pd.DataFrame(rows)
table.to_csv(out / f"forecasts_h0_{cfg['slug']}.csv", index=False)
(out / f"forecast_curves_{cfg['slug']}.json").write_text(json.dumps(curves))
for m in rungs:
    r = t[t["model"] == m].groupby(["method", "hint"])["rate"].mean()
    print(LABELS[m], f"H0 {r['none'][0.0]:.3f} trunc H1 {r['truncation'][1.0]:.3f} mask H1 {r['masking'][1.0]:.3f}", "rows", int((t['model'] == m).sum()))
print({k.value: {a: round(float(b), 3) for a, b in vars(v).items()} for k, v in fit.joint.items()})
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
