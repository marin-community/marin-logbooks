# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build R2 validation rows from the repaired release: empty + reference submissions per changed task."""

import argparse
import base64
import json
from pathlib import Path

import pyarrow.parquet as pq

BATCH = {
    "5e030af33c00": "batch2",
    "cb0200d0d3c2": "batch2",
    "02ba41a8ce8a": "batch2",
    "956111c63ce1": "batch2",
    "3fedce8289dc": "batch2",
    "9fca091a6c28": "batch2",
    "4590ef2358fa": "batch2",
    "2a585f392b4c": "batch1",
    "5b6203556832": "batch1",
    "8bb8de75d128": "batch1",
    "92b058433341": "batch1",
    "8f79724bf9a7": "batch1",
    "e7ecb480d128": "batch1",
    "55c14d5b441d": "batch1",
    "33770ab648ee": "batch3",
    "be0d2eefdc64": "batch3",
    "c47a3bbf4e48": "batch3",
    "d51c97715a54": "batch3",
    "e05d2b9a6acb": "batch3",
    "e6534fddaecd": "batch3",
    "a4f247d11db5": "batch3",
    "bcefaf6e0980": "batch3",
}


def encode(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", required=True, type=Path, help="repaired tasks parquet")
    parser.add_argument("--repairs", required=True, type=Path, help="per-task repair records: <batch>/<short id>/")
    parser.add_argument(
        "--gensim-fixture", required=True, type=Path, help="word2vec keyed-vectors fixture for the gensim task"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = pq.read_table(args.release).to_pylist()
    out = []
    for row in rows:
        short = row["id"].rsplit("-", 1)[-1][:12]
        if short not in BATCH:
            continue
        repair = args.repairs / BATCH[short] / short
        reference = {}
        for path in sorted((repair / "reference").rglob("*")):
            if path.is_file():
                reference[str(path.relative_to(repair / "reference"))] = encode(path)
        if short == "5e030af33c00":
            reference["tests/cache/custom_gensim_vectors.kv"] = encode(args.gensim_fixture)
        out.append(
            {
                "task_id": row["id"],
                "task_spec_json": json.loads(row["task_spec"]),
                "submissions": [{"name": "empty", "files": {}}, {"name": "reference", "files": reference}],
            }
        )
    args.out.write_text(json.dumps(out, indent=1))
    print(args.out, len(out), "rows,", 2 * len(out), "submissions")


if __name__ == "__main__":
    main()
