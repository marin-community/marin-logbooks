#!/usr/bin/env python3
"""Patch one Lean source's seed rows so TASK carries the frozen theorem.

`goedel_v3` rows are agentic traces: in most rows the statement never appears in the text because it lived
in the original sandbox. A seed row without its statement cannot be answered, so this keeps only the rows
that carry a theorem and puts it in one explicit section at the top of TASK. Row counts change and the
manifest has to be refreshed with the builder's publication.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("lean_rows")

THEOREM = re.compile(r"(theorem\s+[\w.'’]+\s*[:({].*?):=\s*by\s*sorry", re.S)


def main() -> None:
    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--shipped", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fs, path = fsspec.core.url_to_fs(args.shipped)
    payload = fs.cat_file(path)
    tbl = pq.read_table(io.BytesIO(payload))
    tasks = tbl["TASK"].to_pylist()
    tids = tbl["TASK_ID"].to_pylist()

    kept: list[int] = []
    rewritten = 0
    for i, (task, tid) in enumerate(zip(tasks, tids)):
        if not (tid or "").startswith(f"{args.slug}:"):
            kept.append(i)
            continue
        m = THEOREM.search(task or "")
        if not m:
            continue
        statement = m.group(0).strip().strip("`")
        header = "## Lean 4 Theorem Signature\n```lean4\nimport Mathlib\n" + statement + "\n```\n\n"
        new_task = header + (task or "")
        tasks[i] = new_task
        rewritten += 1
        kept.append(i)

    out = tbl.take(pa.array(kept, type=pa.int64()))
    out = out.set_column(out.schema.get_field_index("TASK"), "TASK", pa.array([tasks[i] for i in kept], type=pa.string()))
    fs_out, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    local = "/tmp/patched.parquet"
    pq.write_table(out, local, compression="zstd", row_group_size=10000)
    with open(local, "rb") as fh:
        fs_out.pipe_file(f"{root}/seed_tasks.parquet", fh.read())
    summary = {
        "slug": args.slug,
        "rows_in": tbl.num_rows,
        "rows_out": out.num_rows,
        "rewritten": rewritten,
        "dropped": tbl.num_rows - out.num_rows,
        "out": args.out,
    }
    with fs_out.open(f"{root}/patch_summary.json", "wb") as fh:
        fh.write(json.dumps(summary, indent=2).encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
