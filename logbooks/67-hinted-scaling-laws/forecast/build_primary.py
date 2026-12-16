"""Assemble the paper-protocol score set: unhinted and masking rollouts as first sampled (masking keeps the
reference intact, as in the paper's GSM8K setup) and truncation rollouts with the answer redacted.

Usage: python build_primary.py <first-run dir> <redacted-run merged dir> <out dir>
"""
import csv
import glob
import sys
from pathlib import Path

first, redacted, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LAYOUT = {"delphi": ("res", "res"), "mix25": ("cmp/mix25-olympiadbench", "cmp/mix25-olympiadbench"),
          "snowflake": ("cmp/snowflake-olympiadbench", "cmp/snowflake-olympiadbench")}
DELPHI = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22", "1e23"]
MODELS = {"delphi": [f"delphi_{n}" for n in DELPHI], "mix25": ["mix25_d512", "mix25_d768", "mix25_d1024", "mix25_d1536", "mochi_base_completion"],
          "snowflake": ["snowflake_d512", "snowflake_d768", "snowflake_d1024", "snowball_base"]}


def read(paths, label, methods):
    rows = {}
    for path in sorted(paths):
        for row in csv.DictReader(open(path)):
            if row["model"] == label and row.get("passed") and row["method"] in methods:
                rows[(row["method"], f"{float(row['hint']):.1f}", str(row["problem_id"]))] = row["passed"].strip()
    return rows


for family, labels in MODELS.items():
    src, dst = LAYOUT[family]
    (out / dst).mkdir(parents=True, exist_ok=True)
    for label in labels:
        rows = read(glob.glob(f"{first / src}/{label}*.csv"), label, {"none", "masking"})
        rows.update(read(glob.glob(f"{redacted / family}/{label}*.csv"), label, {"truncation"}))
        with open(out / dst / f"{label}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "method", "hint", "problem_id", "passed"])
            for (method, hint, problem), passed in sorted(rows.items()):
                writer.writerow([label, method, hint, problem, passed])
        print(label, len(rows))
