#!/usr/bin/env python3
"""Audit ENV_SPEC coverage across all 30 agentic sources in 20261217-v1."""
import json, sys, tempfile
from collections import defaultdict
from pathlib import Path
import fsspec, pyarrow.parquet as pq

s3_prefix = sys.argv[1].rstrip("/")
fs, root = fsspec.core.url_to_fs(s3_prefix)
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "seed_tasks.parquet"
    fs.get_file(f"{root.rstrip('/')}/seed_tasks.parquet", str(p))
    tbl = pq.read_table(p, columns=["SOURCE", "BACKEND", "ENV_SPEC"])
    srcs = tbl["SOURCE"].to_pylist()
    backs = tbl["BACKEND"].to_pylist()
    envs = tbl["ENV_SPEC"].to_pylist()

stats = defaultdict(lambda: {"n": 0, "has_env": 0, "keys": set(), "sample": ""})
for s, b, e in zip(srcs, backs, envs):
    if b != "daytona:data":
        continue
    st = stats[s]
    st["n"] += 1
    if e and e.strip() not in ("", "{}"):
        st["has_env"] += 1
        try:
            obj = json.loads(e)
            if isinstance(obj, dict):
                st["keys"].update(obj.keys())
        except Exception:
            pass
        if not st["sample"]:
            st["sample"] = e[:260].replace("\n", " ")

print(f"=== AGENTIC ENV AUDIT ({len(stats)} sources) ===")
for s in sorted(stats):
    st = stats[s]
    pct = 100.0 * st["has_env"] / max(1, st["n"])
    print(f"{s:55s} | {st['has_env']:5d}/{st['n']:5d} ({pct:5.1f}%) | keys={sorted(st['keys'])} | sample={st['sample'][:140]}")
