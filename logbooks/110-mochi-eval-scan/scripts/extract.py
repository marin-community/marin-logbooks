"""Read samples, steps and rollouts from each Mochi eval archive into flat parquet files.

Usage: python extract.py <workdir>

<workdir>/roots.txt lists archive roots relative to EVALS_PREFIX, one per line. Output goes to
<workdir>/flat/<root with "/" replaced by "__">.<table>.parquet, and a per-root summary to
<workdir>/summary.json. Needs CoreWeave S3 credentials.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3

EVALS_PREFIX = "s3://marin-us-east-02a/marin/evals/"
TABLES = ("samples", "steps", "rollouts_v1")


def extract_root(root: str, out: Path) -> dict:
    record = {"run": root}
    stem = root.replace("/", "__")
    try:
        view = ReadView(EVALS_PREFIX + root)
        record["tables"] = list(view.table_names())
        record["sealed"] = view.is_sealed()
        for table in TABLES:
            if table not in record["tables"]:
                continue
            rows = view.scan(table)
            if rows is None:
                continue
            pq.write_table(rows, out / f"{stem}.{table}.parquet")
            record[table] = rows.num_rows
    except Exception as exc:  # record the failure for this root and keep scanning the others
        record["error"] = repr(exc)[:300]
    print(json.dumps(record)[:300], flush=True)
    return record


def main() -> None:
    configure_coreweave_s3()
    workdir = Path(sys.argv[1])
    out = workdir / "flat"
    out.mkdir(exist_ok=True)
    roots = [line.strip().strip("/") for line in open(workdir / "roots.txt") if line.strip()]
    with ThreadPoolExecutor(8) as pool:
        summary = list(pool.map(lambda root: extract_root(root, out), roots))
    (workdir / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
