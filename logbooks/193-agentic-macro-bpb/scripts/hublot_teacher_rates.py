# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mirror v2 choice bank to 02a/west-01a and compute exact #155 Hublot per-teacher pass rates."""

from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import json

import pyarrow.parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

SRC_ROOT = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2"
DST_MIRRORS = (
    "s3://marin-us-east-02a/marin/users/<user>/agentic-macro-bpb/v2",
    "s3://marin-us-west-01a/marin/users/<user>/agentic-macro-bpb/v2",
)
OUT_S3 = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v2/hublot_teacher_pass_rates.json"


def scan_parquet(path: str) -> list[dict]:
    with StoragePath(path).open("rb") as f:
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in ("teacher_repo", "teacher_revision", "grade", "source") if c in avail]
        return pf.read(columns=cols).to_pylist()


def main() -> None:
    configure_coreweave_s3()
    manifest = json.loads(StoragePath(prefix_join(SRC_ROOT, "manifest.json")).read_text())
    mirrored = []
    for dst in DST_MIRRORS:
        try:
            for rel in [*manifest["files"].keys(), "manifest.json"]:
                raw = StoragePath(prefix_join(SRC_ROOT, rel)).read_bytes()
                StoragePath(prefix_join(dst, rel)).write_bytes(raw)
            mirrored.append(dst)
            print("MIRRORED:", dst)
        except Exception as exc:
            print("MIRROR_ERR:", dst, exc)

    report = {"mirrored": mirrored, "modes": {}}
    for mode, rdir in (
        ("agentic", "s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222-agentic-v2/rollouts"),
        ("chat", "s3://marin-rno2a/marin/users/<user>/seedtasks/rollouts-20261222/nonagentic_chat/rollouts"),
    ):
        fs, key = url_to_fs(rdir)
        files = []
        for it in fs.ls(key, detail=True):
            bn = it["name"].rsplit("/", 1)[-1]
            if bn.endswith(".parquet"):
                files.append(f"{rdir}/{bn}")
        stats = collections.defaultdict(lambda: {"n": 0, "sum_grade": 0.0, "revisions": collections.Counter(), "by_source": collections.defaultdict(lambda: [0, 0.0])})
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rows in pool.map(scan_parquet, files):
                for r in rows:
                    t = r.get("teacher_repo")
                    g = r.get("grade")
                    if not t or g is None:
                        continue
                    st = stats[t]
                    st["n"] += 1
                    st["sum_grade"] += float(g)
                    if r.get("teacher_revision"):
                        st["revisions"][str(r["teacher_revision"])] += 1
                    src = str(r.get("source") or "")
                    st["by_source"][src][0] += 1
                    st["by_source"][src][1] += float(g)
        mode_out = {}
        for t, st in sorted(stats.items()):
            src_means = [v[1] / v[0] for v in st["by_source"].values() if v[0] > 0]
            mode_out[t] = {
                "n_graded": st["n"],
                "micro_pass_rate": round(st["sum_grade"] / max(st["n"], 1), 4),
                "macro_source_pass_rate": round(sum(src_means) / max(len(src_means), 1), 4),
                "n_sources": len(src_means),
                "top_revision": st["revisions"].most_common(1)[0][0] if st["revisions"] else None,
            }
        report["modes"][mode] = {"n_shards": len(files), "teachers": mode_out}

    StoragePath(OUT_S3).write_text(json.dumps(report, indent=2))
    print("=== HUBLOT REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
