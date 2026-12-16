"""Merge leak-free rollouts for changed prompts with existing rollouts for unchanged prompts.

Usage: python merge_v2.py <old delphi dir> <old mix25 dir> <old snowflake dir> <v2 dir> <changed_keys.json> <out dir>
Writes <out dir>/<family>/<label>.csv (13,818 rows; Mochi base keeps its 658 unhinted rows) and prints a check table.
"""
import csv
import glob
import json
import sys
from pathlib import Path

old_dirs = {"delphi": sys.argv[1], "mix25": sys.argv[2], "snowflake": sys.argv[3]}
v2, out = sys.argv[4], Path(sys.argv[6])
changed = {(m, f"{float(h):.1f}", str(p)) for m, h, p in json.load(open(sys.argv[5]))}
DELPHI = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22", "1e23"]
MODELS = {
    "delphi": [f"delphi_{n}" for n in DELPHI],
    "mix25": ["mix25_d512", "mix25_d768", "mix25_d1024", "mix25_d1536"],
    "snowflake": ["snowflake_d512", "snowflake_d768", "snowflake_d1024", "snowball_base"],
}


def key(row):
    return row["method"], f"{float(row['hint']):.1f}", str(row["problem_id"])


def read(paths, label):
    rows = {}
    for path in sorted(paths):
        for row in csv.DictReader(open(path)):
            if row["model"] == label and row.get("passed"):
                rows[key(row)] = row["passed"].strip()
    return rows


status = []
for family, labels in MODELS.items():
    (out / family).mkdir(parents=True, exist_ok=True)
    for label in labels:
        old = read(glob.glob(f"{old_dirs[family]}/{label}*.csv"), label)
        new = read(glob.glob(f"{v2}/{label}*.csv"), label)
        merged = {k: (new.get(k) if k in changed else v) for k, v in old.items()}
        missing = sum(v is None for v in merged.values())
        errors = sum(v.count("E") for v in merged.values() if v)
        extra = len(set(new) - changed)
        status.append((label, len(old), len(new), missing, errors, extra))
        if missing:
            continue
        with open(out / family / f"{label}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "method", "hint", "problem_id", "passed"])
            for (method, hint, problem), passed in sorted(merged.items()):
                writer.writerow([label, method, hint, problem, passed])
mochi = read(glob.glob(f"{old_dirs['mix25']}/mochi_base_completion*.csv"), "mochi_base_completion")
with open(out / "mix25" / "mochi_base_completion.csv", "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["model", "method", "hint", "problem_id", "passed"])
    for (method, hint, problem), passed in sorted(mochi.items()):
        writer.writerow(["mochi_base_completion", method, hint, problem, passed])
print("mochi_base rows", len(mochi), "methods", {k[0] for k in mochi})
print(f"{'label':18s} old   new  missing  E  new-not-changed")
for row in status:
    print(f"{row[0]:18s} {row[1]:5d} {row[2]:5d} {row[3]:5d} {row[4]:3d} {row[5]:3d}")
