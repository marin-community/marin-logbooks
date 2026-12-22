#!/usr/bin/env python3
"""Inventory every agentic source's environment as the LOCAL-backend analysis needs it."""
from __future__ import annotations

import io
import json
from collections import defaultdict

import fsspec
import pyarrow.parquet as pq

SHIPPED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/seed_tasks.parquet"


def main() -> None:
    fs, path = fsspec.core.url_to_fs(SHIPPED)
    tbl = pq.read_table(io.BytesIO(fs.cat_file(path)), columns=["SOURCE", "TASK_ID", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR", "BACKEND", "HARNESS"])
    stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "types": defaultdict(int), "images": defaultdict(int), "pull": defaultdict(int), "workdirs": defaultdict(int), "ef": defaultdict(int), "harness": defaultdict(int)})
    for source, tid, env, ef, wd, backend, harness in zip(
        tbl["SOURCE"].to_pylist(), tbl["TASK_ID"].to_pylist(), tbl["ENVIRONMENT"].to_pylist(),
        tbl["ENVIRONMENT_FILES"].to_pylist(), tbl["WORKDIR"].to_pylist(), tbl["BACKEND"].to_pylist(),
        tbl["HARNESS"].to_pylist(),
    ):
        if backend != "daytona:data":
            continue
        slug = (tid or "").split(":", 1)[0]
        st = stats[slug]
        st["n"] += 1
        st["harness"][harness or "-"] += 1
        try:
            obj = json.loads(env or "{}")
        except json.JSONDecodeError:
            obj = {}
        st["types"][obj.get("type", "?")] += 1
        image = (obj.get("image") or "").strip()
        if image:
            st["images"][image.split("@")[0][:70]] += 1
        st["pull"][str(obj.get("pullable_from_daytona_data"))] += 1
        st["workdirs"][(wd or "-")[:40]] += 1
        efk = (ef or "").strip()
        key = "none" if not efk else ("inline" if efk.startswith("{") else efk.split("/")[0][:24])
        st["ef"][key] += 1
    print(f"{'slug':52s} {'rows':>5s} {'env types':26s} {'pull':10s} {'env_files':22s} {'workdir'}")
    for slug in sorted(stats):
        st = stats[slug]
        types = ",".join(f"{k}:{v}" for k, v in sorted(st["types"].items()))
        pull = ",".join(f"{k}:{v}" for k, v in sorted(st["pull"].items()))
        ef = ",".join(f"{k}:{v}" for k, v in sorted(st["ef"].items()))
        wd = ",".join(f"{k}:{v}" for k, v in sorted(st["workdirs"].items()))[:28]
        print(f"{slug:52s} {st['n']:5d} {types[:26]:26s} {pull[:10]:10s} {ef[:22]:22s} {wd}")
        if st["images"]:
            print(f"{'':52s} images: {dict(st['images'])}")


if __name__ == "__main__":
    main()
